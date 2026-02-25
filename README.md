# 🤗 Documentation Assistant

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**RAG-based Q&A Assistant for Hugging Face Transformers Documentation**

A production-ready question-answering system that helps developers quickly find answers in the Hugging Face Transformers documentation without reading through multiple pages.

![Architecture](docs/architecture.png)

## ✨ Features

- 🔍 **Semantic Search**: Find relevant documentation using natural language queries
- 🤖 **Local LLM**: TinyLlama for answer generation (works offline, no API keys needed)
- 📚 **RAG Pipeline**: Retrieval-Augmented Generation for accurate, grounded responses
- 🔄 **Re-ranking**: Cross-encoder for improved retrieval quality
- 🐳 **Docker Ready**: Multi-stage Dockerfile for efficient deployment
- 📊 **MLflow Integration**: Track experiments and model performance
- 🔄 **CI/CD**: Jenkins pipeline and GitHub Actions for automated testing and deployment
- ⏰ **Airflow DAG**: Scheduled index updates

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **LLM** | TinyLlama 1.1B Chat |
| **Embeddings** | multilingual-e5-small |
| **Vector DB** | FAISS |
| **Backend** | FastAPI |
| **Frontend** | Gradio |
| **Container** | Docker + Compose |
| **CI/CD** | Jenkins + GitHub Actions |
| **Orchestration** | Airflow |
| **Tracking** | MLflow |

## 📋 Requirements

- Python 3.11+
- 8GB RAM minimum
- Docker (optional, for containerized deployment)

## 🚀 Quick Start

### Option 1: Run Locally

```bash
# Clone the repository
git clone https://github.com/yourusername/doc-assistant.git
cd doc-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Build the index (first time only)
python main.py build-index --max-pages 50

# Run the API
python main.py api

# Or run the Gradio UI
python main.py ui
```

### Option 2: Docker

```bash
# Build and run with Docker Compose
cd docker
docker-compose up -d

# Build index (first time)
docker-compose run index-builder

# Access the services
# API: http://localhost:8000
# UI: http://localhost:7860
# MLflow: http://localhost:5000
```

## 📖 Usage

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/ask` | Ask a question |
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/index/info` | Index statistics |
| POST | `/api/v1/feedback` | Submit feedback |

### Example Request

```bash
curl -X POST "http://localhost:8000/api/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I use pipeline for text classification?"}'
```

### Example Response

```json
{
  "answer": "You can use the pipeline() function for text classification...",
  "sources": [
    {
      "title": "Using Pipelines",
      "url": "https://huggingface.co/docs/transformers/pipelines",
      "score": 0.89
    }
  ],
  "confidence": 0.85,
  "total_latency_ms": 1234.5
}
```

### Gradio Interface

Access the chat interface at `http://localhost:7860`:

![Gradio Interface](docs/gradio-screenshot.png)

## 🏗️ Project Structure

```
.
├── .github/workflows/     # GitHub Actions CI/CD
├── airflow/dags/          # Airflow DAGs
├── docker/                # Docker configuration
├── jenkins/               # Jenkins pipeline
├── src/
│   ├── api/               # FastAPI application
│   ├── data/              # Data processing (parser, cleaner, chunker)
│   ├── models/            # Embeddings and LLM
│   ├── retrieval/         # FAISS index and retriever
│   ├── pipelines/         # Build and evaluation scripts
│   └── ui/                # Gradio interface
├── tests/                 # Unit tests
├── config.py              # Configuration management
├── main.py                # Entry point
└── requirements.txt       # Dependencies
```

## ⚙️ Configuration

Configuration is managed via environment variables or `.env` file:

```bash
# Copy example config
cp .env.example .env

# Edit configuration
nano .env
```

Key settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL_NAME` | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | LLM model |
| `EMBEDDING_MODEL_NAME` | intfloat/multilingual-e5-small | Embedding model |
| `CHUNK_SIZE` | 512 | Token chunk size |
| `CHUNK_OVERLAP` | 50 | Token overlap |
| `RETRIEVAL_TOP_K` | 5 | Documents to retrieve |
| `USE_RERANKER` | true | Enable re-ranking |

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_chunker.py -v
```

## 📊 Evaluation

The system includes evaluation metrics for retrieval quality:

```bash
# Run evaluation
python main.py evaluate
```

Metrics include:
- **Hit Rate @ k**: Is relevant doc in top-k?
- **MRR**: Mean Reciprocal Rank
- **Recall @ k**: Fraction of relevant docs retrieved
- **NDCG @ k**: Normalized Discounted Cumulative Gain

## 🔄 MLOps Pipeline

### Jenkins Pipeline

The Jenkinsfile includes stages for:
1. Checkout
2. Lint (Ruff, Black, isort)
3. Test (pytest with coverage)
4. Security Scan (Safety, Bandit)
5. Build Docker Image
6. Push to Registry
7. Deploy

### Airflow DAG

Daily index update workflow:
1. Check for documentation updates
2. Download new content
3. Rebuild embeddings
4. Update FAISS index
5. Health check

### GitHub Actions

Automated CI/CD on push/PR:
- Lint and format check
- Run tests
- Build Docker image
- Security scan
- Deploy (main branch only)

## 📈 Performance

| Metric | Value |
|--------|-------|
| Retrieval Latency | ~50ms |
| Generation Latency | ~1-2s |
| Total End-to-End | ~2-3s |
| Memory Usage | ~3-4GB |

## 🔮 Future Improvements

- [ ] Add Prometheus + Grafana monitoring
- [ ] Implement A/B testing for model comparison
- [ ] Migrate to Qdrant/Weaviate for larger datasets
- [ ] Add user feedback loop for improvement
- [ ] Support multiple documentation sources
- [ ] Add streaming responses

## 🤝 Contributing

Contributions are welcome! Please read our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Hugging Face](https://huggingface.co/) for Transformers library and documentation
- [TinyLlama](https://github.com/jzhang38/TinyLlama) for the efficient LLM
- [Sentence Transformers](https://www.sbert.net/) for embedding models
- [FAISS](https://github.com/facebookresearch/faiss) for vector search

---

Built with ❤️ for the ML/NLP community
