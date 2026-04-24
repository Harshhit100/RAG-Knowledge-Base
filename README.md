# ⬡ RAG Knowledge Base

> An enterprise-grade internal knowledge base powered by Retrieval-Augmented Generation (RAG). Upload documents, search semantically, and get LLM-synthesized answers with source citations — a self-hosted Confluence/Notion alternative built on Python, FastAPI, pgvector, and OpenAI/Anthropic.

---

## Architecture

```
┌─────────────┐     ┌────────────────────────────────────────────┐
│   Browser   │────▶│              FastAPI Application            │
│    UI +     │     │                                            │
│  REST API   │◀────│  /api/v1/documents   (upload, CRUD)        │
└─────────────┘     │  /api/v1/collections (organize)            │
                    │  /api/v1/search      (semantic + RAG)       │
                    └──────────┬─────────────────────────────────┘
                               │
          ┌────────────────────┼──────────────────────┐
          ▼                    ▼                       ▼
  ┌──────────────┐   ┌─────────────────┐   ┌──────────────────┐
  │  Document    │   │   pgvector DB   │   │  OpenAI /        │
  │  Processor   │   │  (PostgreSQL)   │   │  Anthropic API   │
  │              │   │                 │   │                  │
  │ PDF → chunks │   │ documents       │   │ text-embedding-  │
  │ MD → chunks  │   │ document_chunks │   │ 3-small          │
  │ DOCX → chunks│   │ collections     │   │ + gpt-4o /       │
  └──────┬───────┘   │ search_history  │   │ claude-3-5-sonnet│
         │           └────────┬────────┘   └──────────────────┘
         │                    │
         └────────────────────┘
              Embed + Store (HNSW index)
```

### RAG Pipeline

```
Query ──▶ Embed Query ──▶ HNSW ANN Search ──▶ Full-Text Search
                                   └──────── RRF Fusion ──────────▶ Top-K Chunks
                                                                           │
                                                               LLM Synthesis (with citations)
                                                                           │
                                                               Answer + [Source N] citations
```

---

## Features

| Feature | Details |
|---|---|
| **Document Formats** | PDF, Markdown, TXT, DOCX |
| **Chunking** | Recursive (default), Markdown header-aware, configurable size/overlap |
| **Embeddings** | OpenAI `text-embedding-3-small` (1536d), batched with retry |
| **Vector Search** | pgvector HNSW index for sub-millisecond ANN |
| **Full-Text Search** | PostgreSQL `tsvector` GIN index |
| **Hybrid Search** | Reciprocal Rank Fusion (RRF) combining both |
| **LLM Synthesis** | OpenAI GPT-4o or Anthropic Claude 3.5 Sonnet |
| **Streaming** | SSE streaming responses via `/search/ask/stream` |
| **Multi-turn** | Conversation history support |
| **Collections** | Logical document groupings (like Confluence spaces) |
| **Source Citations** | Inline `[Source N]` with page/section references |
| **Async Processing** | Document ingestion is fully async (non-blocking) |

---

## Quick Start

### 1. Prerequisites
- Python 3.12+
- PostgreSQL 16 with pgvector extension
- OpenAI API key (or Anthropic API key)

### 2. Install

```bash
git clone <repo>
cd rag-knowledge-base

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env .env
# Edit .env — set OPENAI_API_KEY and DATABASE_URL
```

### 4. Start with Docker (recommended)

```bash
# Starts PostgreSQL + pgvector + the API server
docker-compose up -d

# Check logs
docker-compose logs -f api
```

### 5. Start manually

```bash
# Start PostgreSQL separately, then:
python -m uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) → Web UI  
Open [http://localhost:8000/docs](http://localhost:8000/docs) → Swagger API docs

---

## API Reference

### Upload a Document
```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@architecture.pdf" \
  -F "collection_id=<optional-uuid>"
```

### Ask a Question (RAG)
```bash
curl -X POST http://localhost:8000/api/v1/search/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does the authentication system work?",
    "top_k": 5,
    "search_mode": "hybrid"
  }'
```

### Semantic Search (no LLM)
```bash
curl -X POST http://localhost:8000/api/v1/search/ \
  -H "Content-Type: application/json" \
  -d '{
    "query": "database connection pooling",
    "top_k": 10,
    "search_mode": "semantic"
  }'
```

### Streaming Response
```bash
curl -N -X POST http://localhost:8000/api/v1/search/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain the deployment process"}'
```

---

## Project Structure

```
rag-knowledge-base/
├── app/
│   ├── api/
│   │   ├── collections.py     # Collection CRUD
│   │   ├── documents.py       # Upload, list, delete
│   │   ├── health.py          # Health check
│   │   └── search.py          # Semantic search + RAG
│   ├── core/
│   │   ├── config.py          # Pydantic Settings
│   │   ├── exceptions.py      # Domain exceptions
│   │   └── logging.py         # Structlog setup
│   ├── db/
│   │   └── session.py         # SQLAlchemy async engine
│   ├── frontend/
│   │   └── templates/
│   │       └── index.html     # Single-page UI
│   ├── models/
│   │   └── models.py          # SQLAlchemy ORM models
│   ├── schemas/
│   │   └── schemas.py         # Pydantic request/response
│   ├── services/
│   │   ├── document_processor.py  # Parse → clean → chunk
│   │   ├── document_service.py    # Ingestion orchestration
│   │   ├── embedding_service.py   # OpenAI embeddings w/ batching
│   │   ├── rag_pipeline.py        # LLM synthesis
│   │   ├── search_service.py      # Query orchestration
│   │   └── vector_store.py        # pgvector CRUD + hybrid search
│   └── main.py                # FastAPI app factory
├── alembic/                   # DB migrations
├── docker/
│   └── Dockerfile
├── scripts/
│   └── init_db.sql
├── tests/
│   └── test_rag_kb.py
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | — | Your OpenAI API key |
| `OPENAI_LLM_MODEL` | `gpt-4o` | LLM model for synthesis |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Tokens per chunk |
| `CHUNK_OVERLAP` | `200` | Token overlap between chunks |
| `TOP_K_RESULTS` | `5` | Chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.70` | Min cosine similarity |
| `MAX_FILE_SIZE_MB` | `50` | Max upload size |
| `ENABLE_STREAMING` | `true` | SSE streaming support |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Production Checklist

- [ ] Set `APP_ENV=production`
- [ ] Change `APP_SECRET_KEY` to a secure random string
- [ ] Set `DEBUG=false`
- [ ] Configure CORS `allow_origins` to your actual domain
- [ ] Use a managed PostgreSQL instance (AWS RDS, Supabase, etc.)
- [ ] Set up proper file storage (S3 instead of local disk)
- [ ] Add authentication middleware (API keys, OAuth)
- [ ] Configure rate limiting
- [ ] Set up log aggregation (CloudWatch, Datadog)
- [ ] Monitor embedding API costs
