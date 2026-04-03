import os
from dataclasses import dataclass, field


def _storage_dir() -> str:
    return os.getenv("STORAGE_DIR", "storage") or "storage"


def _uploads_dir() -> str:
    return os.getenv("UPLOADS_DIR", os.path.join(_storage_dir(), "uploads"))


def _faiss_dir() -> str:
    return os.getenv("FAISS_DIR", os.path.join(_storage_dir(), "faiss"))


def _index_path() -> str:
    return os.getenv("FAISS_INDEX_PATH", os.path.join(_faiss_dir(), "index.faiss"))


def _meta_path() -> str:
    return os.getenv("FAISS_META_PATH", os.path.join(_faiss_dir(), "meta.json"))


@dataclass(frozen=True)
class Settings:
    # Storage
    storage_dir: str = field(default_factory=_storage_dir)
    uploads_dir: str = field(default_factory=_uploads_dir)
    faiss_dir: str = field(default_factory=_faiss_dir)
    index_path: str = field(default_factory=_index_path)
    meta_path: str = field(default_factory=_meta_path)

    # Embeddings — Gemini
    gemini_embeddings_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBEDDINGS_MODEL", "models/text-embedding-004")
        or "models/text-embedding-004"
    )
    gemini_embeddings_batch_size: int = field(
        default_factory=lambda: int(os.getenv("GEMINI_EMBEDDINGS_BATCH_SIZE", "64"))
    )
    gemini_embeddings_dim: int = field(
        default_factory=lambda: int(os.getenv("GEMINI_EMBEDDINGS_DIM", "0"))
    )

    # Chunking
    chunk_size_chars: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE_CHARS", "1200")))
    chunk_overlap_chars: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))
    )

    # Retrieval
    default_top_k: int = field(default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "5")))
    max_context_chunks: int = field(
        default_factory=lambda: int(os.getenv("MAX_CONTEXT_CHUNKS", "8"))
    )

    # LLM — Gemini
    gemini_api_key: str = field(default_factory=lambda: (os.getenv("GEMINI_API_KEY") or "").strip())
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-1.5-flash") or "gemini-1.5-flash"
    )
    gemini_temperature: float = field(
        default_factory=lambda: float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
    )