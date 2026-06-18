"""
main.py - FastAPI application with dynamic vector KB and hardened RAG.

Endpoints:
    POST /knowledge/add             - Add a text chunk
    POST /knowledge/add_document    - Add a full document (auto-chunked)
    POST /knowledge/upload          - Upload .txt/.md file (auto-chunked)
    POST /knowledge/search          - Search the KB
    GET  /knowledge/stats            - KB statistics
    GET  /knowledge/chunks           - List all chunks
    DELETE /knowledge/chunk/{id}     - Delete a chunk
    POST /knowledge/clear            - Clear all chunks
    POST /knowledge/export           - Export KB as JSON
    POST /knowledge/import           - Import KB from JSON file
"""
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag_engine import RAGEngine, QueryResult, clear_cache, get_cache_stats
from knowledge_base import kb

DEFAULT_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "30"))
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", ""))

engine: Optional[RAGEngine] = None


def _status_to_http_code(status: str, timed_out: bool) -> int:
    if status == "degraded":
        return 504 if timed_out else 502
    return 200


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    try:
        engine = RAGEngine(api_key=GEMINI_API_KEY, timeout=DEFAULT_TIMEOUT)
        count = kb.seed_default()
        if count > 0:
            print(f"[INFO] Seeded KB with {count} default chunks")
        print(f"[INFO] Engine initialised (provider=gemini, model={engine.model}, timeout={DEFAULT_TIMEOUT}s)")
    except ValueError as e:
        print(f"[ERROR] Failed to initialise engine: {e}", file=sys.stderr)
    yield
    print("[INFO] Shutting down.")


app = FastAPI(
    title="RAG Production Hardening - Phase 3 (Dynamic Vector KB)",
    description="Timeout-guarded Gemini RAG with dynamic vector knowledge base.",
    version="3.2.0",
    lifespan=lifespan,
)


# ── RAG models ────────────────────────────────────────────────────────────

class AskLLMRequest(BaseModel):
    question: str = Field(..., min_length=1)


class AskLLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class AskLLMResponse(BaseModel):
    source: str = "llm"
    answer: str
    status: str  # "success" | "cache_fallback" | "degraded"
    cached: bool
    timed_out: bool
    usage: AskLLMUsage


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    timeout: Optional[int] = Field(None, gt=0)


class BatchChatRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=50)
    timeout: Optional[int] = Field(None, gt=0)


class ChatResponse(BaseModel):
    query_id: str
    query: str
    answer: str
    confidence: str
    status: str
    cached: bool
    timed_out: bool
    error: Optional[str]
    elapsed_seconds: float
    usage: AskLLMUsage
    sources: list[dict]
    timestamp: str


class BatchResponse(BaseModel):
    run_id: str
    timestamp: str
    total_queries: int
    results: list[ChatResponse]


# ── KB management models ──────────────────────────────────────────────────

class AddDocumentRequest(BaseModel):
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class AddTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    metadata: Optional[dict] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(3, ge=1, le=20)


class KnowledgeResponse(BaseModel):
    success: bool
    message: str
    data: Optional[dict] = None


def _usage_model(result: QueryResult) -> AskLLMUsage:
    u = result.usage or {}
    return AskLLMUsage(
        prompt_tokens=u.get("prompt_tokens", 0),
        completion_tokens=u.get("completion_tokens", 0),
        total_tokens=u.get("total_tokens", 0),
    )


# ── RAG endpoints ─────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    if engine is None:
        return JSONResponse(status_code=503, content={
            "status": "unavailable",
            "detail": "Engine not initialised (check GEMINI_API_KEY)",
            "knowledge_base": kb.stats(),
            "cache_stats": get_cache_stats(),
        })
    return {
        "status": "ok", "provider": "gemini", "model": engine.model,
        "timeout_seconds": engine.timeout,
        "knowledge_base": kb.stats(), "cache_stats": get_cache_stats(),
    }


@app.post("/askllm", response_model=AskLLMResponse)
async def ask_llm(req: AskLLMRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Server not initialised")
    result: QueryResult = await asyncio.to_thread(engine.query, req.question)

    if result.status == "cache_fallback":
        print(f"[CACHE FALLBACK] {req.question[:60]}... ({result.error})")
    elif result.status == "degraded":
        print(f"[DEGRADED] {req.question[:60]}... ({result.error})")

    resp = AskLLMResponse(
        source="llm", answer=result.answer,
        status=result.status, cached=result.cached, timed_out=result.timed_out,
        usage=_usage_model(result),
    )
    code = _status_to_http_code(result.status, result.timed_out)
    if code != 200:
        return JSONResponse(status_code=code, content=resp.model_dump())
    return resp


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Server not initialised")
    qid = f"Q{datetime.now(timezone.utc).strftime('%H%M%S%f')}"
    active_engine = engine
    if req.timeout is not None and req.timeout != engine.timeout:
        active_engine = RAGEngine(api_key=GEMINI_API_KEY, timeout=req.timeout, model=engine.model)
    result: QueryResult = await asyncio.to_thread(active_engine.query, req.query)
    chat_resp = ChatResponse(
        query_id=qid, query=req.query, answer=result.answer,
        confidence=result.confidence, status=result.status,
        cached=result.cached, timed_out=result.timed_out,
        error=result.error, elapsed_seconds=result.elapsed_seconds,
        usage=_usage_model(result), sources=result.sources,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    code = _status_to_http_code(result.status, result.timed_out)
    if code != 200:
        return JSONResponse(status_code=code, content=chat_resp.model_dump())
    return chat_resp


@app.post("/chat/batch", response_model=BatchResponse)
async def chat_batch(req: BatchChatRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Server not initialised")
    run_id = f"BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    active_engine = engine
    if req.timeout is not None and req.timeout != engine.timeout:
        active_engine = RAGEngine(api_key=GEMINI_API_KEY, timeout=req.timeout, model=engine.model)

    async def _run_one(i: int, q: str) -> ChatResponse:
        result: QueryResult = await asyncio.to_thread(active_engine.query, q)
        return ChatResponse(
            query_id=f"Q{i + 1:02d}", query=q, answer=result.answer,
            confidence=result.confidence, status=result.status,
            cached=result.cached, timed_out=result.timed_out,
            error=result.error, elapsed_seconds=result.elapsed_seconds,
            usage=_usage_model(result), sources=result.sources,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    results = await asyncio.gather(*[_run_one(i, q) for i, q in enumerate(req.queries)])
    return BatchResponse(
        run_id=run_id, timestamp=datetime.now(timezone.utc).isoformat(),
        total_queries=len(results), results=list(results),
    )


@app.post("/cache/clear")
async def cache_clear():
    cleared = clear_cache()
    return {"cleared": cleared, "cache_stats": get_cache_stats()}


@app.get("/cache/stats")
async def cache_stats():
    return get_cache_stats()


# ── Knowledge Base management endpoints ──────────────────────────────────

@app.post("/knowledge/add", response_model=KnowledgeResponse)
async def knowledge_add(req: AddTextRequest):
    try:
        chunk_id = kb.add_text(req.text, req.metadata)
        return KnowledgeResponse(
            success=True, message=f"Chunk added: {chunk_id}",
            data={"chunk_id": chunk_id, "total_chunks": kb.size},
        )
    except Exception as e:
        return KnowledgeResponse(success=False, message=f"Failed: {e}")


@app.post("/knowledge/add_document", response_model=KnowledgeResponse)
async def knowledge_add_document(req: AddDocumentRequest):
    try:
        chunk_ids = kb.add_document(req.title, req.content)
        return KnowledgeResponse(
            success=True, message=f"Document '{req.title}' added: {len(chunk_ids)} chunks",
            data={"chunk_ids": chunk_ids, "total_chunks": kb.size},
        )
    except Exception as e:
        return KnowledgeResponse(success=False, message=f"Failed: {e}")


@app.post("/knowledge/search")
async def knowledge_search(req: SearchRequest):
    results = kb.search(req.query, top_k=req.top_k)
    return {"query": req.query, "results": results, "total_results": len(results)}


@app.get("/knowledge/stats")
async def knowledge_stats():
    return kb.stats()


@app.get("/knowledge/chunks")
async def knowledge_chunks():
    return {"total_chunks": kb.size, "chunks": kb.list_chunks()}


@app.delete("/knowledge/chunk/{chunk_id}")
async def knowledge_delete_chunk(chunk_id: str):
    deleted = kb.delete_chunk(chunk_id)
    if deleted:
        return KnowledgeResponse(
            success=True, message=f"Chunk {chunk_id} deleted",
            data={"total_chunks": kb.size},
        )
    raise HTTPException(status_code=404, detail=f"Chunk {chunk_id} not found")


@app.post("/knowledge/clear")
async def knowledge_clear():
    count = kb.clear()
    return KnowledgeResponse(
        success=True, message=f"Cleared {count} chunks",
        data={"total_chunks": kb.size},
    )


@app.post("/knowledge/export")
async def knowledge_export():
    data = json.loads(kb.to_json())
    return JSONResponse(content=data)


@app.post("/knowledge/import")
async def knowledge_import(filepath: str = ""):
    if not filepath or not os.path.exists(filepath):
        raise HTTPException(status_code=400, detail=f"File not found: {filepath}")
    try:
        count = kb.from_json(filepath=filepath)
        return KnowledgeResponse(
            success=True, message=f"Imported {count} chunks from {filepath}",
            data={"total_chunks": kb.size},
        )
    except Exception as e:
        return KnowledgeResponse(success=False, message=f"Failed: {e}")



@app.post("/knowledge/upload", response_model=KnowledgeResponse)
async def knowledge_upload(file: UploadFile = File()):
    """Upload a .txt or .md file, auto-chunk it, and add to the knowledge base.
    
    The filename (without extension) becomes the document title.
    Supported formats: .txt, .md
    """
    # Validate file extension
    allowed_extensions = {".txt", ".md"}
    filename = file.filename or "untitled.txt"
    _, ext = os.path.splitext(filename)
    ext = ext.lower()
    
    if ext not in allowed_extensions:
        return KnowledgeResponse(
            success=False,
            message=f"Unsupported file type '{ext}'. Allowed: {', '.join(allowed_extensions)}",
        )
    
    # Read content
    try:
        raw = await file.read()
        content_text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return KnowledgeResponse(
            success=False,
            message="File must be valid UTF-8 text",
        )
    
    if not content_text:
        return KnowledgeResponse(
            success=False,
            message="File is empty",
        )
    
    # Use filename without extension as document title
    title = filename.rsplit(".", 1)[0] if "." in filename else filename
    
    # Add to KB (auto-chunked)
    chunk_ids = kb.add_document(title, content_text)
    
    return KnowledgeResponse(
        success=True,
        message=f"File '{filename}' uploaded and added as {len(chunk_ids)} chunk(s)",
        data={
            "filename": filename,
            "title": title,
            "chunk_ids": chunk_ids,
            "total_chunks": kb.size,
        },
    )



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
