import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load env from next to this file so OPENAI_API_KEY works when uvicorn's cwd is not `backend/`.
_BACKEND_DIR = Path(__file__).resolve().parent

from app.api import router
from app.settings import Settings
from app.vector_store import VectorStore
from app.llm import LLMClient


def create_app() -> FastAPI:
    load_dotenv(_BACKEND_DIR / ".env")
    load_dotenv()

    # Some SDKs treat an empty OPENAI_BASE_URL as a literal base URL (`""`),
    # which then produces "missing http:// or https://" errors.
    # If the variable is empty, remove it so the SDK can use its default.
    if (os.getenv("OPENAI_BASE_URL") or "").strip() == "":
        os.environ.pop("OPENAI_BASE_URL", None)
    if (os.getenv("OPENAI_API_BASE_URL") or "").strip() == "":
        os.environ.pop("OPENAI_API_BASE_URL", None)

    app = FastAPI(title="Knowledge-base Search Engine", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.on_event("startup")
    def _startup() -> None:
        # Shared state used by request handlers.
        settings = Settings()
        app.state.settings = settings
        app.state.vector_store = VectorStore(settings=settings)
        app.state.llm = LLMClient(settings=settings)

    return app


app = create_app()

