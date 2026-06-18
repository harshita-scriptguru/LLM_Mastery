# Runbook - RAG Production Hardening (Phase 3, Dynamic Vector KB)

## Overview

Gemini-backed RAG service with a **dynamic vector knowledge base** (replacing the old static 20-chunk + TF-IDF approach):

- **Vector embeddings** via Gemini `text-embedding-004` for semantic search
- **Dynamic KB** — add documents/chunks at runtime via API endpoints
- **Hard timeout** enforced by `ThreadPoolExecutor` + `Future.result(timeout=...)`
- **Unified cache fallback** for both timeouts and API errors
- **Deterministic test suite** using monkeypatching (no network dependency)

## Architecture

```
                     ┌─────────────────────────┐
                     │   Dynamic KnowledgeBase  │
                     │  (Gemini text-embedding  │
Query ─────────────► │   -004 embeddings)        │──► Cosine Similarity Search
                     │  - 20 default chunks     │
                     │  - add_text()            │
                     │  - add_document()        │
                     └──────────┬──────────────┘
                                │ top-3 chunks
                                ▼
                     ┌──────────────────────────┐
                     │    RAGEngine.query()      │
                     │  - Build prompt           │──► ThreadPoolExecutor
                     │  - Call Gemini (timeout)  │    │
                     │  - Cache on fail          │    ▼
                     │  - Degraded on no cache   │  Gemini API
                     └──────────────────────────┘
```

## 1. Dynamic Knowledge Base

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/knowledge/add` | Add a single text chunk |
| `POST` | `/knowledge/add_document` | Add a document (auto-chunked with overlap) |
| `POST` | `/knowledge/upload` | Upload a `.txt` or `.md` file (auto-chunked) |
| `POST` | `/knowledge/search` | Search by semantic similarity |
| `GET` | `/knowledge/stats` | KB statistics (chunks, documents, model) |
| `GET` | `/knowledge/chunks` | List all chunks |
| `DELETE` | `/knowledge/chunk/{id}` | Delete a chunk |
| `POST` | `/knowledge/clear` | Clear all chunks |
| `POST` | `/knowledge/export` | Export KB as JSON |
| `POST` | `/knowledge/import` | Import KB from JSON file |

### Adding Content

### Uploading Files

```bash
# Upload a .md file
curl -X POST http://localhost:8000/knowledge/upload \
  -F "file=@document.md"

# Upload a .txt file
curl -X POST http://localhost:8000/knowledge/upload \
  -F "file=@notes.txt"

# Response
{
  "success": true,
  "message": "File 'document.md' uploaded and added as 3 chunk(s)",
  "data": {
    "filename": "document.md",
    "title": "document",
    "chunk_ids": ["a1b2c3d4", "e5f6g7h8", "i9j0k1l2"],
    "total_chunks": 23
  }
}
```

## 5. Running


```bash
# Single chunk
curl -X POST http://localhost:8000/knowledge/add \
  -H "Content-Type: application/json" \
  -d '{"text": "Kubernetes is a container orchestrator", "metadata": {"doc": "K8s"}}'

# Full document (auto-chunked)
curl -X POST http://localhost:8000/knowledge/add_document \
  -H "Content-Type: application/json" \
  -d '{"title": "Kubernetes Guide", "content": "Kubernetes is... (long text)"}'

# Search
curl -X POST http://localhost:8000/knowledge/search \
  -H "Content-Type: application/json" \
  -d '{"query": "container orchestration", "top_k": 3}'
```

## 2. Default Knowledge Base

On startup, the KB is auto-seeded with **20 chunks across 5 topics**:
- Python Basics & Libraries (4 chunks)
- Machine Learning & Neural Networks (4 chunks)
- RAG & Vector Databases (4 chunks)
- Software Engineering & REST APIs (4 chunks)
- Cloud Computing & DevOps (4 chunks)

These provide out-of-the-box retrieval for common questions.

## 3. Timeout Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LLM_TIMEOUT` | 30s | Hard timeout via `Future.result(timeout=...)` |
| `LLM_MAX_WORKERS` | 8 | Thread pool size for timed-out call cleanup |

The SDK-level `http_options.timeout` is in **milliseconds** (`int(self.timeout * 1000)`) as a secondary safety net.

## 4. Response Statuses

| Status | Meaning | HTTP Code |
|--------|---------|-----------|
| `success` | Fresh Gemini answer | 200 |
| `cache_fallback` | Live call failed; served from cache | 200 |
| `degraded`, timed_out | Timeout, no cache | 504 |
| `degraded`, not timed_out | Other error, no cache | 502 |


```bash
pip install -r requirements.txt
export GEMINI_API_KEY=AIza...
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## 6. Tests

```bash
export GEMINI_API_KEY=AIza...
python3 test_hardening.py
```

Tests 1-9 and 11 are **deterministic** — they monkeypatch both `_call_gemini` and `_get_embedding` so no network calls are made. Test 10 is an optional live smoke test (skipped without a key).

Test 11 validates dynamic KB operations: `add_text`, `add_document`, `search`, `stats`, `list_chunks`, `delete_chunk`, `clear`.
