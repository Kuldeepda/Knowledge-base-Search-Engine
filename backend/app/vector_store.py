from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from google import genai

from app.chunking import Chunk
from app.settings import Settings


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


class VectorStore:
    def __init__(self, *, settings: Settings):
        self.settings = settings
        self.storage_dir = Path(settings.storage_dir)
        self.faiss_dir = Path(settings.faiss_dir)
        self.index_path = Path(settings.index_path)
        self.meta_path = Path(settings.meta_path)

        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "uploads").mkdir(parents=True, exist_ok=True)

        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        self._client = genai.Client(api_key=settings.gemini_api_key)
        self.embedding_dim = int(settings.gemini_embeddings_dim) if settings.gemini_embeddings_dim else 3072

        self.index: faiss.Index
        self.meta: list[dict[str, Any]]
        self._load_or_create()

    def _load_or_create(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with self.meta_path.open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
            if len(self.meta) != int(self.index.ntotal):
                raise RuntimeError(
                    "FAISS index and metadata size mismatch: "
                    f"index.ntotal={self.index.ntotal}, len(meta)={len(self.meta)}"
                )
            self.embedding_dim = int(self.index.d)
            return

        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.meta = []
        self._persist()

    def _persist(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    def add_chunks(self, chunks: list[Chunk]) -> dict[str, Any]:
        if not chunks:
            return {"added": 0}

        texts = [c.text for c in chunks]
        embeddings = self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        start_id = int(self.index.ntotal)
        self.index.add(embeddings)

        for i, chunk in enumerate(chunks):
            self.meta.append({
                "vector_id": start_id + i,
                "text": chunk.text,
                "metadata": chunk.metadata,
            })

        self._persist()
        return {"added": len(chunks)}

    def search(self, *, query: str, top_k: int) -> list[dict[str, Any]]:
        if int(self.index.ntotal) == 0:
            return []

        top_k = max(1, min(top_k, int(self.index.ntotal)))
        q_emb = self._embed_texts([query], task_type="RETRIEVAL_QUERY")

        scores, indices = self.index.search(q_emb, top_k)

        out: list[dict[str, Any]] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0 or idx >= len(self.meta):
                continue
            record = self.meta[idx]
            out.append({
                "score": float(score),
                "text": record["text"],
                "metadata": record["metadata"],
            })
        return out

    def _embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        """
        Embed texts using the new google.genai client.
        task_type: 'RETRIEVAL_DOCUMENT' for indexing, 'RETRIEVAL_QUERY' for search.
        """
        all_embs: list[list[float]] = []

        for text in texts:
            resp = self._client.models.embed_content(
                model=self.settings.gemini_embeddings_model,
                contents=text,
                config={"task_type": task_type},
            )
            all_embs.append(resp.embeddings[0].values)
            time.sleep(0.5)  # avoid rate limiting on free tier

        arr = np.asarray(all_embs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.embedding_dim:
            raise RuntimeError(
                f"Embedding dimension mismatch: got {arr.shape} but expected {self.embedding_dim}"
            )
        return _normalize_rows(arr)