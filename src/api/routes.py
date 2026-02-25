"""
API routes for the Documentation Assistant.
"""

import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger

from src.api.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IndexInfoResponse,
    Source,
)
from src.retrieval.retriever import Retriever

router = APIRouter()


# Global components (will be set by dependencies)
_retriever: Optional[Retriever] = None
_llm_generator = None
_reranker = None


def get_retriever() -> Retriever:
    """Get the retriever instance."""
    if _retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retriever not initialized",
        )
    return _retriever


def set_retriever(retriever: Retriever) -> None:
    """Set the retriever instance."""
    global _retriever
    _retriever = retriever


def get_llm_generator():
    """Get the LLM generator instance."""
    if _llm_generator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM generator not initialized",
        )
    return _llm_generator


def set_llm_generator(generator) -> None:
    """Set the LLM generator instance."""
    global _llm_generator
    _llm_generator = generator


def get_reranker():
    """Get the reranker instance."""
    return _reranker


def set_reranker(reranker) -> None:
    """Set the reranker instance."""
    global _reranker
    _reranker = reranker


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal error"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
    summary="Ask a question",
    description="Ask a question about Hugging Face Transformers documentation.",
)
async def ask(request: AskRequest) -> AskResponse:
    """
    Ask a question and get an answer based on documentation.
    
    The system will:
    1. Embed the question
    2. Retrieve relevant documents from the index
    3. Optionally re-rank the results
    4. Generate an answer using the LLM
    """
    start_time = time.time()
    
    try:
        retriever = get_retriever()
        llm = get_llm_generator()
        
        # Retrieve documents
        retrieval_start = time.time()
        context, documents = retriever.get_context(
            query=request.question,
            top_k=request.top_k,
            max_tokens=request.max_context_tokens,
        )
        retrieval_latency = (time.time() - retrieval_start) * 1000
        
        # Re-rank if enabled
        if request.use_reranker and documents:
            reranker = get_reranker()
            if reranker:
                doc_dicts = [
                    {
                        "text": doc.text,
                        "title": doc.title,
                        "source_url": doc.source_url,
                        "section": doc.section,
                    }
                    for doc in documents
                ]
                reranked = reranker.rerank(request.question, doc_dicts, top_k=min(5, len(doc_dicts)))
                # Update documents with reranked order
                documents = [
                    doc for doc in documents
                    if doc.chunk_id in [d.get("chunk_id", d.get("source_url")) for d in reranked]
                ][:len(reranked)]
                # Update context
                context = "\n\n---\n\n".join(
                    f"[{doc.title}]\n{doc.text}" for doc in documents
                )
        
        # Generate answer
        generation_start = time.time()
        result = llm.generate_rag_response(
            question=request.question,
            context=context,
        )
        generation_latency = (time.time() - generation_start) * 1000
        
        # Calculate total latency
        total_latency = (time.time() - start_time) * 1000
        
        # Build sources
        sources = [
            Source(
                title=doc.title,
                url=doc.source_url,
                section=doc.section,
                score=doc.score,
            )
            for doc in documents[:5]  # Limit to top 5 sources
        ]
        
        # Calculate confidence (average of top scores)
        confidence = sum(doc.score for doc in documents[:3]) / min(3, len(documents)) if documents else 0.0
        
        return AskResponse(
            answer=result.text,
            sources=sources,
            confidence=confidence,
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=generation_latency,
            total_latency_ms=total_latency,
            tokens_used=result.total_tokens,
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing question: {str(e)}",
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the health status of the service.",
)
async def health() -> HealthResponse:
    """
    Health check endpoint.
    
    Returns the status of the service and its components.
    """
    components = {}
    
    # Check retriever
    try:
        retriever = get_retriever()
        if retriever.index is not None:
            components["retriever"] = "healthy"
        else:
            components["retriever"] = "no_index"
    except Exception:
        components["retriever"] = "unavailable"
    
    # Check LLM
    try:
        llm = get_llm_generator()
        components["llm"] = "healthy"
    except Exception:
        components["llm"] = "unavailable"
    
    # Check reranker
    if get_reranker():
        components["reranker"] = "healthy"
    else:
        components["reranker"] = "disabled"
    
    # Determine overall status
    if all(v in ["healthy", "disabled", "no_index"] for v in components.values()):
        status_value = "healthy"
    else:
        status_value = "degraded"
    
    return HealthResponse(
        status=status_value,
        components=components,
    )


@router.get(
    "/index/info",
    response_model=IndexInfoResponse,
    summary="Index information",
    description="Get information about the document index.",
)
async def index_info() -> IndexInfoResponse:
    """
    Get information about the document index.
    
    Returns statistics about the indexed documents.
    """
    retriever = get_retriever()
    
    if retriever.index is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Index not loaded",
        )
    
    stats = retriever.index.get_stats()
    
    return IndexInfoResponse(
        total_documents=len(set(
            meta.get("source_url", "")
            for meta in retriever.index.doc_metadata.values()
        )),
        total_chunks=stats["total_vectors"],
        embedding_dimension=stats["dimension"],
        embedding_model=retriever.embedding_model.model_name if retriever.embedding_model else "unknown",
        llm_model=_llm_generator.model_name if _llm_generator else "unknown",
        last_updated=None,  # TODO: Track this
    )


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Submit feedback",
    description="Submit feedback on an answer.",
)
async def feedback(request: FeedbackRequest) -> FeedbackResponse:
    """
    Submit feedback on an answer.
    
    This helps improve the system over time.
    """
    # Log feedback
    logger.info(
        f"Feedback received: rating={request.rating}, "
        f"question={request.question[:50]}..., "
        f"comment={request.comment}"
    )
    
    # TODO: Store feedback in database or file
    
    return FeedbackResponse(
        status="received",
        message="Thank you for your feedback!",
    )
