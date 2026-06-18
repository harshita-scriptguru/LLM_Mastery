"""
rag_engine.py - Production-hardened RAG engine (Gemini backend).

Dynamic vector KB replaces the old static 20-chunk + TF-IDF approach.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Optional

try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except ImportError:
    pass

from google import genai
from google.genai import types as genai_types

from retriever import retrieve

DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MODEL = "gemini-2.0-flash"
TOP_K = 3
MAX_WORKERS = int(os.environ.get("LLM_MAX_WORKERS", "8"))

_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=MAX_WORKERS, thread_name_prefix="llm-call"
)


@dataclass
class QueryResult:
    answer: str
    confidence: str
    sources: list[dict]
    status: str  # "success" | "cache_fallback" | "degraded"
    cached: bool
    timed_out: bool
    error: Optional[str]
    elapsed_seconds: float = 0.0
    usage: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


_cache: dict[str, dict] = {}
_hit_count: int = 0
_miss_count: int = 0


def _cache_key(query: str, model: str) -> str:
    raw = f"{query}::model={model}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key: str) -> Optional[dict]:
    global _hit_count, _miss_count
    entry = _cache.get(key)
    if entry is None:
        _miss_count += 1
        return None
    _hit_count += 1
    return entry


def _cache_set(key: str, answer: str, confidence: str, sources: list,
               usage: Optional[dict]) -> None:
    _cache[key] = {
        "answer": answer, "confidence": confidence,
        "sources": sources, "usage": usage,
    }


def get_cache_stats() -> dict:
    return {"size": len(_cache), "hits": _hit_count, "misses": _miss_count}


def clear_cache() -> int:
    global _cache, _hit_count, _miss_count
    count = len(_cache)
    _cache.clear()
    _hit_count = 0
    _miss_count = 0
    return count


TOKEN_LOG_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "token_usage.log"
)


def log_token_usage(usage: Optional[dict], status: str, query: str) -> None:
    usage = usage or {}
    try:
        with open(TOKEN_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"status={status} "
                f"prompt={usage.get('prompt_tokens', 0)} "
                f"completion={usage.get('completion_tokens', 0)} "
                f"total={usage.get('total_tokens', 0)} "
                f"query={query[:80]}\n"
            )
    except OSError:
        pass


def _build_prompt(query: str, chunks: list[dict]) -> tuple[str, str]:
    context = "\n\n".join(
        f"[chunkId: {c['chunkId']}] {c['text']}" for c in chunks
    )
    system = (
        "You are a precise question-answering assistant. "
        "Answer the user's question using ONLY the provided context. "
        "If the context does not contain enough information to answer, "
        "say 'I cannot find relevant information to answer this question.' "
        "Be concise and accurate."
    )
    user = f"CONTEXT:\n{context}\n\nQUESTION: {query}"
    return system, user


def _sources_from_chunks(chunks: list[dict]) -> list[dict]:
    return [{"chunkId": c["chunkId"], "doc": c["doc"], "score": c["score"]}
            for c in chunks]


class RAGEngine:
    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        model: str = "",
    ):
        self.timeout = timeout
        self.model = model or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get(
            "GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", "")
        )
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is required. Set GEMINI_API_KEY or GOOGLE_API_KEY, "
                "or pass api_key= explicitly."
            )
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=genai_types.HttpOptions(timeout=int(self.timeout * 1000)),
        )

    def query(self, query: str) -> QueryResult:
        start = time.time()
        chunks = retrieve(query, top_k=TOP_K)
        ck = _cache_key(query, self.model)

        future = _executor.submit(self._call_gemini, query, chunks)

        try:
            answer, confidence, usage = future.result(timeout=self.timeout)
        except concurrent.futures.TimeoutError:
            elapsed = time.time() - start
            return self._fallback(
                ck, chunks, elapsed,
                timed_out=True,
                reason=f"LLM call exceeded {self.timeout}s timeout",
            )
        except Exception as exc:
            elapsed = time.time() - start
            return self._fallback(
                ck, chunks, elapsed,
                timed_out=False,
                reason=f"LLM call failed: {exc}",
            )

        elapsed = time.time() - start
        sources = _sources_from_chunks(chunks)
        _cache_set(ck, answer, confidence, sources, usage)
        log_token_usage(usage, "success", query)

        return QueryResult(
            answer=answer, confidence=confidence, sources=sources,
            status="success", cached=False, timed_out=False,
            error=None, elapsed_seconds=round(elapsed, 3), usage=usage,
        )

    def _fallback(self, ck: str, chunks: list[dict], elapsed: float,
                  timed_out: bool, reason: str) -> QueryResult:
        cached = _cache_get(ck)
        sources = _sources_from_chunks(chunks)

        if cached is not None:
            log_token_usage(cached.get("usage"), "cache_fallback", reason)
            return QueryResult(
                answer=cached["answer"], confidence=cached["confidence"],
                sources=cached["sources"], status="cache_fallback",
                cached=True, timed_out=timed_out,
                error=f"{reason}; served from cache",
                elapsed_seconds=round(elapsed, 3), usage=cached.get("usage"),
            )

        log_token_usage(None, "degraded", reason)
        msg = (
            "I'm sorry, I couldn't process your request right now. "
            "The AI service did not respond in time. Please try again in a moment."
            if timed_out else
            "I'm sorry, I couldn't process your request right now "
            "due to an upstream error. Please try again in a moment."
        )
        return QueryResult(
            answer=msg, confidence="low", sources=sources,
            status="degraded", cached=False, timed_out=timed_out,
            error=f"{reason} and no cache available",
            elapsed_seconds=round(elapsed, 3),
        )

    def _call_gemini(self, query: str, chunks: list[dict]) -> tuple[str, str, dict]:
        system, user = _build_prompt(query, chunks)
        resp = self.client.models.generate_content(
            model=self.model, contents=user,
            config=genai_types.GenerateContentConfig(
                system_instruction=system, temperature=0.0, max_output_tokens=500,
            ),
        )
        if not resp.candidates:
            raise RuntimeError("Gemini returned no candidates (blocked/safety filter)")
        try:
            answer = resp.text.strip()
        except (ValueError, AttributeError) as e:
            reason = resp.candidates[0].finish_reason if resp.candidates else "unknown"
            raise RuntimeError(f"Gemini blocked (finish_reason={reason}): {e}") from e

        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if resp.usage_metadata:
            usage = {
                "prompt_tokens": resp.usage_metadata.prompt_token_count or 0,
                "completion_tokens": resp.usage_metadata.candidates_token_count or 0,
                "total_tokens": resp.usage_metadata.total_token_count or 0,
            }
        has_answer = len(answer) > 10 and "cannot find" not in answer.lower()
        confidence = "high" if has_answer and chunks else "low"
        return answer, confidence, usage
