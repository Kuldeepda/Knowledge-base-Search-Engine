from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Chunk:
    text: str
    metadata: dict[str, Any]


def chunk_text(text: str, *, chunk_size_chars: int, chunk_overlap_chars: int) -> list[str]:
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be > 0")
    if chunk_overlap_chars < 0:
        raise ValueError("chunk_overlap_chars must be >= 0")

    # Prevent overlap >= size which would lead to an infinite loop.
    chunk_overlap_chars = min(chunk_overlap_chars, chunk_size_chars - 1)

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size_chars, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = end - chunk_overlap_chars

    return chunks


def chunk_documents(
    documents: list[Any],
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in documents:
        pieces = chunk_text(
            doc.text,
            chunk_size_chars=chunk_size_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )
        for chunk_idx, piece in enumerate(pieces):
            out.append(
                Chunk(
                    text=piece,
                    metadata={**doc.metadata, "chunk_index": chunk_idx},
                )
            )
    return out

