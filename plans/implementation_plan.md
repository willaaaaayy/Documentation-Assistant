# Documentation Assistant - Implementation Plan

## Project Overview

**RAG-based Assistant for Hugging Face Transformers Documentation**

A production-ready Q&A system that helps developers quickly find answers in the Hugging Face Transformers documentation without reading through multiple pages.

### Technical Stack Summary

| Component | Technology | Justification |
|-----------|------------|---------------|
| LLM | TinyLlama (1.1B) | Fits 8GB RAM, fast inference, good quality |
| Embeddings | multilingual-e5-small | Multilingual support, compact size |
| Vector DB | FAISS | Simple, fast, no external service needed |
| Backend | FastAPI | Async, auto-docs, production-ready |
| Frontend | Gradio | Quick to build, chat interface included |
| Container | Docker + Compose | Isolation, reproducibility |
| CI/CD | Jenkins + GitHub Actions | Industry standard |
| Orchestration | Airflow | Scheduled index updates |
| Experiment Tracking | MLflow | Parameter and metric logging |

---

## System Architecture

```mermaid
flowchart TB
    subgraph User Layer
        UI[Gradio Chat Interface]
    end
    
    subgraph API Layer
        FAST[FastAPI Backend]
        ASK[/ask endpoint]
        HEALTH[/health endpoint]
    end
    
    subgraph RAG Pipeline
        RETRIEVE[Retriever Module]
        GENERATE[Generator Module]
        RERANK[Re-ranker Module]
    end
    
    subgraph Data Layer
        FAISS[(FAISS Index)]
        CHUNKS[(Document Chunks)]
        EMBED[Embedding Model]
        LLM[TinyLlama LLM]
    end
    
    subgraph MLOps Layer
        MLFLOW[(MLflow Server)]
        AIRFLOW[Airflow Scheduler]
        JENKINS[Jenkins CI/CD]
    end
    
    UI --> FAST
    FAST --> ASK
    FAST --> HEALTH
    ASK --> RETRIEVE
    RETRIEVE --> FAISS
    RETRIEVE --> EMBED
    RETRIEVE --> RERANK
    RERANK --> GENERATE
    GENERATE --> LLM
    LLM --> FAST
    FAST --> UI
    
    AIRFLOW --> FAISS
    MLFLOW --> RETRIEVE
    MLFLOW --> GENERATE
    JENKINS --> FAST
```

---

## Project Structure

```
nlpmlopsproj/
├── .github/
│   └── workflows/
│       ├── lint.yml              # Ruff, black, isort checks
│       └── test.yml              # Run pytest on PR
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── parser.py             # HTML documentation parser
│   │   ├── cleaner.py            # Text cleaning utilities
│   │   └── chunker.py            # Text chunking with overlap
│   ├── models/
│   │   ├── __init__.py
│   │   ├── embeddings.py         # E5 embedding wrapper
│   │   └── llm.py                # TinyLlama wrapper
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── index.py              # FAISS index management
│   │   ├── retriever.py          # Search functionality
│   │   └── reranker.py           # Re-ranking logic
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI application
│   │   ├── routes.py             # API endpoints
│   │   ├── schemas.py            # Pydantic models
│   │   └── dependencies.py       # Dependency injection
│   ├── ui/
│   │   ├── __init__.py
│   │   └── gradio_app.py         # Gradio interface
│   └── pipelines/
│       ├── __init__.py
│       ├── build_index.py        # Index building script
│       └── evaluate.py           # Evaluation metrics
├── docker/
│   ├── Dockerfile                # Multi-stage build
│   ├── Dockerfile.airflow        # Airflow container
│   └── docker-compose.yml        # Service orchestration
├── airflow/
│   ├── dags/
│   │   └── update_index_dag.py   # Daily index update
│   └── plugins/
├── jenkins/
│   └── Jenkinsfile               # CI/CD pipeline
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_embedding_tests.ipynb
│   └── 03_rag_evaluation.ipynb
├── tests/
│   ├── __init__.py
│   ├── test_parser.py
│   ├── test_chunker.py
│   ├── test_retriever.py
│   └── test_api.py
├── data/
│   ├── raw/                      # Downloaded HTML files
│   ├── processed/                # Cleaned chunks
│   └── index/                    # FAISS index files
├── mlruns/                       # MLflow tracking data
├── plans/
│   └── implementation_plan.md    # This document
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
├── config.py                     # Configuration management
├── README.md
└── main.py                       # Entry point
```

---

## Implementation Details

### Stage 1: Data Collection and Preparation

#### 1.1 Documentation Parser

**File:** `src/data/parser.py`

```python
# Key functionality:
# - Scrape https://huggingface.co/docs/transformers/
# - Extract main content, ignoring navigation/footer
# - Preserve code blocks and headers
# - Store URL mapping for citations
```

**Approach:**
- Use `BeautifulSoup4` for HTML parsing
- Target specific CSS selectors for main content
- Handle both static and JavaScript-rendered pages
- Rate limiting: 1 request/second to be respectful

#### 1.2 Text Cleaning

**File:** `src/data/cleaner.py`

**Processing steps:**
1. Remove HTML tags while preserving structure
2. Normalize whitespace
3. Extract code blocks with language markers
4. Preserve header hierarchy for context
5. Remove boilerplate (navigation, footer, ads)

#### 1.3 Chunking Strategy

**File:** `src/data/chunker.py`

**Parameters to experiment with:**
- Chunk size: 256-512 tokens (smaller for precise retrieval)
- Overlap: 50-100 tokens (maintain context across boundaries)
- Split on: paragraphs, then sentences

**Metadata per chunk:**
```python
{
    "chunk_id": str,
    "text": str,
    "source_url": str,
    "title": str,
    "section": str,
    "chunk_index": int,
    "total_chunks": int
}
```

---

### Stage 2: RAG Pipeline

#### 2.1 Embedding Model

**File:** `src/models/embeddings.py`

**Model:** `intfloat/multilingual-e5-small`
- Dimension: 384
- Supports 100+ languages
- Size: ~470MB
- Inference: ~10ms per sentence on CPU

**Optimization for 8GB RAM:**
- Load model once at startup
- Use batch processing for indexing
- Cache embeddings to disk

#### 2.2 FAISS Index

**File:** `src/retrieval/index.py`

**Index type:** `IndexFlatIP` (inner product for normalized vectors)
- Simple and exact search
- Can upgrade to `IndexIVFFlat` for larger datasets
- Persist to disk for fast startup

#### 2.3 Retriever

**File:** `src/retrieval/retriever.py`

```python
def retrieve(query: str, k: int = 5) -> list[Document]:
    # 1. Embed query
    # 2. Search FAISS index
    # 3. Return top-k with scores
```

#### 2.4 Re-ranker (Optional Enhancement)

**File:** `src/retrieval/reranker.py`

**Approach:** Cross-encoder re-ranking
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Re-rank top-20 results from FAISS
- Return top-5 after re-ranking

#### 2.5 LLM Generator

**File:** `src/models/llm.py`

**Model:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Parameters: 1.1B
- Size: ~2GB in FP16
- Fits comfortably in 8GB RAM with embeddings

**Prompt Template:**
```
You are a helpful assistant for Hugging Face Transformers documentation.
Answer the question based only on the provided context.
If the context does not contain the answer, say so politely.

Context:
{context}

Question: {question}

Answer:
```

**Generation parameters:**
- max_new_tokens: 256
- temperature: 0.7
- top_p: 0.9

---

### Stage 3: API and UI

#### 3.1 FastAPI Backend

**File:** `src/api/main.py`

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| POST | /ask | Submit question, get answer |
| GET | /health | Service health check |
| GET | /metrics | Prometheus metrics (optional) |

**Request/Response Schema:**

```python
class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    
class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: float
    latency_ms: float
```

#### 3.2 Gradio Interface

**File:** `src/ui/gradio_app.py`

**Features:**
- Chat-style interface
- Source citations displayed
- Example questions provided
- Clear conversation button

---

### Stage 4: MLOps

#### 4.1 Docker Configuration

**Multi-stage Dockerfile:**

```dockerfile
# Stage 1: Builder
FROM python:3.11-slim as builder
# Install dependencies, download models

# Stage 2: Runtime
FROM python:3.11-slim
# Copy only necessary files
# Optimized for size
```

**Estimated image size:** ~4-5GB (models included)

#### 4.2 Docker Compose

**Services:**
1. `api` - FastAPI application
2. `ui` - Gradio interface
3. `mlflow` - Experiment tracking (optional)

#### 4.3 Jenkins Pipeline

**Jenkinsfile stages:**
1. Checkout
2. Lint (ruff, black)
3. Test (pytest)
4. Build Docker image
5. Push to registry
6. Deploy (optional)

#### 4.4 Airflow DAG

**File:** `airflow/dags/update_index_dag.py`

**Schedule:** Daily at 2 AM

**Tasks:**
1. Check for documentation updates
2. Download new/changed pages
3. Rebuild chunks
4. Regenerate embeddings
5. Update FAISS index
6. Notify on success/failure

#### 4.5 MLflow Integration

**Tracked parameters:**
- chunk_size, chunk_overlap
- embedding_model
- top_k, reranker settings
- generation parameters

**Tracked metrics:**
- retrieval_latency
- generation_latency
- total_latency
- answer_relevance_score

---

### Stage 5: Testing and Evaluation

#### 5.1 Unit Tests

- Parser tests with sample HTML
- Chunker tests for edge cases
- Retriever tests with mock index
- API endpoint tests

#### 5.2 Evaluation Metrics

**Retrieval Quality:**
- Hit Rate @ k: Is relevant doc in top-k?
- MRR (Mean Reciprocal Rank): Position of first relevant doc
- Recall @ k: Fraction of relevant docs retrieved

**Generation Quality:**
- Faithfulness: Does answer match context?
- Relevance: Does answer address question?
- Conciseness: Is answer appropriately detailed?

**Test Dataset:**
Create 20-50 question-answer pairs manually for evaluation.

---

## Memory Optimization for 8GB RAM

| Component | Memory Usage | Optimization |
|-----------|--------------|--------------|
| TinyLlama | ~2GB | Load in FP16, use device_map |
| E5 Embeddings | ~500MB | Load once, share across requests |
| FAISS Index | ~100-500MB | Use memory-mapped index |
| API/FastAPI | ~100MB | Standard usage |
| **Total** | ~3-4GB | Leaves room for OS and buffers |

**Additional optimizations:**
- Use `torch.inference_mode()` for generation
- Implement request batching
- Add model unloading for idle periods

---

## Execution Timeline

The implementation should proceed in the following order:

1. **Project Setup** - Create structure, install dependencies
2. **Data Pipeline** - Parser, cleaner, chunker
3. **RAG Core** - Embeddings, index, retriever, generator
4. **API Layer** - FastAPI endpoints
5. **UI Layer** - Gradio interface
6. **MLOps** - Docker, Jenkins, Airflow
7. **Testing** - Unit tests, evaluation
8. **Documentation** - README, examples

---

## Success Criteria

- [ ] System answers 80%+ of test questions correctly
- [ ] End-to-end latency < 5 seconds
- [ ] Docker container starts in < 2 minutes
- [ ] All tests pass
- [ ] CI/CD pipeline runs successfully
- [ ] README provides clear usage instructions

---

## Future Enhancements

1. **Monitoring:** Add Prometheus + Grafana
2. **A/B Testing:** Compare different models/configurations
3. **Scaling:** Migrate to Qdrant/Weaviate for larger datasets
4. **Feedback Loop:** Collect user ratings for improvement
5. **Multi-language:** Full Russian documentation support