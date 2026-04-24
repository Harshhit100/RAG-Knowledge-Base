"""
RAG Knowledge Base — FastAPI application entry point.
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api import collections, documents, health, search
from app.core.config import get_settings
from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    EmbeddingError,
    FileTooLargeError,
    KnowledgeBaseError,
    LLMError,
    UnsupportedFileTypeError,
)
from app.core.logging import get_logger, setup_logging
from app.db.session import create_tables

setup_logging()
logger = get_logger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG Knowledge Base", env=settings.app_env)
    await create_tables()
    logger.info("Database ready")
    yield
    logger.info("Shutting down RAG Knowledge Base")


app = FastAPI(
    title="RAG Knowledge Base",
    description="""
## Internal Knowledge Base powered by RAG

Upload documents (PDF, Markdown, DOCX, TXT) and query them using natural language.

### Features
- **Hybrid Search**: Combines semantic (vector) + full-text search with RRF fusion
- **LLM Synthesis**: Grounded answers with inline source citations
- **Multi-collection**: Organize documents into logical spaces
- **Streaming**: SSE streaming for real-time answer generation
- **Conversation**: Multi-turn chat with conversation history
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── Middleware ────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if not settings.is_production else ["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    elapsed_ms = int((time.monotonic() - start) * 1000)
    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    logger.debug(
        "HTTP request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        latency_ms=elapsed_ms,
    )
    return response


# ─── Exception Handlers ────────────────────────────────────────────────────

@app.exception_handler(DocumentNotFoundError)
async def document_not_found_handler(request: Request, exc: DocumentNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(UnsupportedFileTypeError)
async def unsupported_file_type_handler(request: Request, exc: UnsupportedFileTypeError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(FileTooLargeError)
async def file_too_large_handler(request: Request, exc: FileTooLargeError):
    return JSONResponse(status_code=413, content={"detail": str(exc)})


@app.exception_handler(EmbeddingError)
async def embedding_error_handler(request: Request, exc: EmbeddingError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(LLMError)
async def llm_error_handler(request: Request, exc: LLMError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(KnowledgeBaseError)
async def kb_error_handler(request: Request, exc: KnowledgeBaseError):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# ─── Routers ───────────────────────────────────────────────────────────────

API_PREFIX = "/api/v1"

app.include_router(health.router)
app.include_router(documents.router, prefix=API_PREFIX)
app.include_router(collections.router, prefix=API_PREFIX)
app.include_router(search.router, prefix=API_PREFIX)

# ─── Static Files & Frontend ───────────────────────────────────────────────

import os
from pathlib import Path

static_dir = Path(__file__).parent / "frontend" / "static"
templates_dir = Path(__file__).parent / "frontend" / "templates"

if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

templates = Jinja2Templates(directory=str(templates_dir))


@app.get("/", include_in_schema=False)
async def serve_ui(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
        log_config=None,  # We handle logging ourselves
    )
