from __future__ import annotations

from typing import Any

from app.llm import LLMClient
from app.settings import Settings


def _format_context(chunks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for i, ch in enumerate(chunks, start=1):
        md = ch.get("metadata", {}) or {}
        doc_name = md.get("doc_name", "unknown")
        page = md.get("page", "?")
        chunk_index = md.get("chunk_index", "?")
        parts.append(
            f"[{i}] doc={doc_name}, page={page}, chunk={chunk_index}\n{ch.get('text','')}\n"
        )
    return "\n".join(parts).strip()


def synthesize_answer(
    *,
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    settings: Settings,
    llm: LLMClient,
) -> dict[str, Any]:
    retrieved_chunks = retrieved_chunks[: settings.max_context_chunks]
    context = _format_context(retrieved_chunks)

    system_prompt = (
        "You are a helpful assistant for answering questions using a provided knowledge base. "
        "Use ONLY the supplied context to answer. "
        "If the context does not contain enough information, say you don't know."
    )

    user_prompt = (
        "Using these documents, answer the user's question succinctly.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer guidelines:\n"
        "- Be concise.\n"
        "- If you reference specific facts, ensure they are supported by the context.\n"
        "- End with a short 'Sources' list referencing the [numbers] from the context."
    )

    answer_text = llm.generate_answer(system_prompt=system_prompt, user_prompt=user_prompt)

    # Provide sources as context ids used (best-effort).
    sources = []
    for i, ch in enumerate(retrieved_chunks, start=1):
        md = ch.get("metadata", {}) or {}
        doc_name = md.get("doc_name", "unknown")
        page = md.get("page", "?")
        sources.append(f"[{i}] {doc_name} (page {page})")

    return {"answer": answer_text, "sources": sources, "context_used": len(retrieved_chunks)}

