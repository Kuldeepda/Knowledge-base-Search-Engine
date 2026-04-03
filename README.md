# Unthink - Knowledge-base Search Engine (RAG)

This repo provides a simple end-to-end knowledge-base search engine:
- Ingest multiple `.txt` and `.pdf` documents
- Chunk + embed them into a persistent FAISS vector index
- Retrieve relevant chunks for a user query
- Use an LLM to synthesize a succinct answer from retrieved context

## Architecture
- Backend: `FastAPI`
- Retrieval: OpenAI embeddings + `FAISS` (persisted to `storage/faiss/`)
- Synthesis: OpenAI Chat Completions (configurable via env)
- Optional frontend: plain `frontend/index.html`

## Prerequisites
- Python 3.10+
- For ingestion + answer synthesis: `OPENAI_API_KEY` set in your environment

## Setup
```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configure environment
Copy environment example:
```powershell
Copy-Item ".env.example" ".env"
```
Edit `.env` and set `OPENAI_API_KEY`.

Put the real key in **`backend/.env`**, not only in `.env.example`. The app loads **`backend/.env` automatically** (even if you start `uvicorn` from the repo root).

## Run Backend
```powershell
uvicorn main:app --reload --port 8000
```
Open:
- `GET http://localhost:8000/health`

## Ingest Documents
Use the sample docs:
```powershell
curl.exe -X POST "http://localhost:8000/ingest" ^
  -F "files=@sample_docs/doc1.txt" ^
  -F "files=@sample_docs/doc2.txt"
```
If you prefer the frontend, see the next section.

## Query
```powershell
curl.exe -X POST "http://localhost:8000/query" ^
  -H "Content-Type: application/json" ^
  -d "{""question"":""What is FastAPI?"",""top_k"":5}"
```

## Optional Frontend
Open `frontend/index.html` in your browser and point it at your backend URL (default: `http://localhost:8000`).

## Storage
Persistent vector index and metadata are saved under:
- `storage/faiss/index.faiss`
- `storage/faiss/meta.json`

Uploads are written under:
- `storage/uploads/<uuid>/...`

## Publishing to GitHub (optional)
From the repo root:
```powershell
git init
git add .
git commit -m "Add knowledge-base RAG search engine"
```
Then create a new GitHub repository and push your branch.

## Notes / Next Improvements
- Better chunking (token-aware) and per-document versioning
- Support for deletion/re-indexing
- Add chunk-level citations with spans

