from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader


@dataclass(frozen=True)
class TextDocument:
    text: str
    metadata: dict[str, Any]


def load_documents(file_path: Path, doc_name: str) -> list[TextDocument]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(file_path=file_path, doc_name=doc_name)
    if suffix in {".txt", ".md", ".markdown", ".rtf", ".csv"}:
        return _load_text(file_path=file_path, doc_name=doc_name)

    # Default: try as text. If it fails, the caller will surface the error.
    return _load_text(file_path=file_path, doc_name=doc_name)


def _load_text(file_path: Path, doc_name: str) -> list[TextDocument]:
    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        # Avoid ingesting empty docs.
        return []
    return [TextDocument(text=text, metadata={"doc_name": doc_name, "page": 1})]


def _load_pdf(file_path: Path, doc_name: str) -> list[TextDocument]:
    reader = PdfReader(str(file_path))
    out: list[TextDocument] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        # Extracting text can fail for some PDFs; keep those pages empty.
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        out.append(TextDocument(text=page_text, metadata={"doc_name": doc_name, "page": page_idx}))
    return out

