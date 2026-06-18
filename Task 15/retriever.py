"""
retriever.py — Wrapper around the dynamic KnowledgeBase singleton.

Usage:
    from retriever import retrieve
    chunks = retrieve("What is Python?", top_k=3)
"""

from knowledge_base import kb

TOP_K = 3


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Retrieve top-k chunks via vector similarity search."""
    return kb.search(query, top_k=top_k)


def get_all_chunks() -> list[dict]:
    """Get all chunks (for diagnostics / backwards compat)."""
    return kb.list_chunks()
