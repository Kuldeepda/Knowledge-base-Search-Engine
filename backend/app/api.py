from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from app.chunking import chunk_documents
from app.loaders import load_documents
from app.rag import synthesize_answer


router = APIRouter()


@router.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Knowledge-base Search Engine",
        "docs": "/docs",
        "openapi": "/openapi.json",
        "endpoints": {
            "health": "GET /health",
            "ingest": "POST /ingest (multipart files)",
            "query": "POST /query (JSON body)",
        },
        "note": "Open /docs in the browser to try the API interactively.",
    }


@router.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer from ingested docs.")
    top_k: int = Field(5, ge=1, le=50, description="How many chunks to retrieve.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    context_used: int


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/ingest")
async def ingest(
    request: Request,
    files: list[UploadFile] = File(..., description="One or more .txt/.pdf documents."),
) -> dict[str, Any]:
    settings = request.app.state.settings
    vector_store = request.app.state.vector_store

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    uploads_dir = Path(settings.uploads_dir)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    added_chunks_total = 0
    files_saved = 0

    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename:
            continue

        content = await upload.read()
        if not content:
            continue

        doc_folder = uploads_dir / str(uuid.uuid4())
        doc_folder.mkdir(parents=True, exist_ok=True)
        save_path = doc_folder / filename
        save_path.write_bytes(content)
        files_saved += 1

        documents = load_documents(save_path, doc_name=filename)
        chunks = chunk_documents(
            documents,
            chunk_size_chars=settings.chunk_size_chars,
            chunk_overlap_chars=settings.chunk_overlap_chars,
        )
        if not chunks:
            continue
        try:
            res = vector_store.add_chunks(chunks)
            added_chunks_total += int(res.get("added", 0))
        except Exception as e:
            # OpenAI SDK errors (e.g. 429 insufficient_quota) arrive here as non-RuntimeError exceptions.
            raise HTTPException(status_code=500, detail=str(e)) from e

    return {"files_saved": files_saved, "added_chunks": added_chunks_total}


@router.post("/query", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    settings = request.app.state.settings
    vector_store = request.app.state.vector_store
    llm = request.app.state.llm

    try:
        retrieved = vector_store.search(query=body.question, top_k=body.top_k)
        if not retrieved:
            return QueryResponse(
                answer="I don't know based on the ingested documents.",
                sources=[],
                context_used=0,
            )

        out = synthesize_answer(
            question=body.question,
            retrieved_chunks=retrieved,
            settings=settings,
            llm=llm,
        )
    except Exception as e:
        # Typically missing OPENAI_API_KEY, connectivity issues, or LLM failures.
        raise HTTPException(status_code=500, detail=str(e)) from e

    return QueryResponse(
        answer=out["answer"],
        sources=out["sources"],
        context_used=int(out["context_used"]),
    )

