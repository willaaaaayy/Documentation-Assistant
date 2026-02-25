"""
FastAPI application for Documentation Assistant.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from config import settings
from src.api.routes import (
    router,
    set_llm_generator,
    set_reranker,
    set_retriever,
)
from src.models.embeddings import EmbeddingModel
from src.models.llm import LLMGenerator
from src.retrieval.index import FAISSIndex
from src.retrieval.reranker import ReRanker
from src.retrieval.retriever import Retriever


# Global components
embedding_model: Optional[EmbeddingModel] = None
llm_generator: Optional[LLMGenerator] = None
retriever: Optional[Retriever] = None
reranker: Optional[ReRanker] = None


def initialize_components() -> None:
    """Initialize all components."""
    global embedding_model, llm_generator, retriever, reranker
    
    logger.info("Initializing components...")
    
    # Initialize embedding model
    logger.info(f"Loading embedding model: {settings.embedding_model_name}")
    embedding_model = EmbeddingModel(
        model_name=settings.embedding_model_name,
        cache_dir=str(settings.models_cache_dir),
        device=settings.llm_device,
    )
    
    # Initialize LLM generator
    logger.info(f"Loading LLM: {settings.llm_model_name}")
    llm_generator = LLMGenerator(
        model_name=settings.llm_model_name,
        cache_dir=str(settings.models_cache_dir),
        device=settings.llm_device,
        max_new_tokens=settings.llm_max_new_tokens,
        temperature=settings.llm_temperature,
        top_p=settings.llm_top_p,
    )
    
    # Initialize retriever
    retriever = Retriever(
        embedding_model=embedding_model,
        top_k=settings.retrieval_top_k,
    )
    
    # Load index if exists
    index_path = settings.index_dir
    if (index_path / "index.faiss").exists():
        logger.info(f"Loading index from {index_path}")
        retriever.load_index(index_path)
    else:
        logger.warning(f"Index not found at {index_path}. Run build_index.py first.")
    
    # Initialize reranker if enabled
    if settings.use_reranker:
        logger.info(f"Loading reranker: {settings.reranker_model_name}")
        reranker = ReRanker(
            model_name=settings.reranker_model_name,
            cache_dir=str(settings.models_cache_dir),
            device=settings.llm_device,
        )
    
    # Set components in routes
    set_retriever(retriever)
    set_llm_generator(llm_generator)
    set_reranker(reranker)
    
    logger.info("Components initialized successfully")


def cleanup_components() -> None:
    """Cleanup components on shutdown."""
    global llm_generator
    
    logger.info("Cleaning up components...")
    
    if llm_generator:
        llm_generator.unload_model()
    
    logger.info("Cleanup complete")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    initialize_components()
    yield
    # Shutdown
    cleanup_components()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Documentation Assistant",
        description="RAG-based Q&A system for Hugging Face Transformers documentation",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routers
    app.include_router(router, prefix="/api/v1")
    
    # Add root endpoint
    @app.get("/")
    async def root():
        return {
            "name": "Documentation Assistant",
            "version": "0.1.0",
            "docs": "/docs",
            "health": "/api/v1/health",
        }
    
    return app


# Create the app instance
app = create_app()


def main():
    """Run the API server."""
    import uvicorn
    
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=False,
    )


if __name__ == "__main__":
    main()
