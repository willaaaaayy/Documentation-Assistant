"""
Pydantic schemas for API request/response models.
"""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class Source(BaseModel):
    """Source document reference."""

    title: str = Field(..., description="Document title")
    url: str = Field(..., description="Source URL")
    section: str = Field(default="", description="Section name")
    score: float = Field(..., description="Relevance score")


class AskRequest(BaseModel):
    """Request model for /ask endpoint."""

    question: str = Field(
        ...,
        description="Question to ask",
        min_length=3,
        max_length=1000,
        examples=["How do I use pipeline for text classification?"],
    )
    top_k: int = Field(
        default=5,
        description="Number of documents to retrieve",
        ge=1,
        le=20,
    )
    use_reranker: bool = Field(
        default=True,
        description="Whether to use re-ranking",
    )
    max_context_tokens: int = Field(
        default=2000,
        description="Maximum tokens in context",
        ge=100,
        le=4000,
    )


class AskResponse(BaseModel):
    """Response model for /ask endpoint."""

    answer: str = Field(..., description="Generated answer")
    sources: list[Source] = Field(
        default_factory=list,
        description="Source documents used",
    )
    confidence: float = Field(
        default=0.0,
        description="Confidence score (0-1)",
        ge=0.0,
        le=1.0,
    )
    retrieval_latency_ms: float = Field(
        default=0.0,
        description="Retrieval latency in milliseconds",
    )
    generation_latency_ms: float = Field(
        default=0.0,
        description="Generation latency in milliseconds",
    )
    total_latency_ms: float = Field(
        default=0.0,
        description="Total latency in milliseconds",
    )
    tokens_used: int = Field(
        default=0,
        description="Total tokens used",
    )


class HealthResponse(BaseModel):
    """Response model for /health endpoint."""

    status: str = Field(default="healthy", description="Service status")
    version: str = Field(default="0.1.0", description="API version")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Current timestamp",
    )
    components: dict[str, str] = Field(
        default_factory=dict,
        description="Component statuses",
    )


class IndexInfoResponse(BaseModel):
    """Response model for /index/info endpoint."""

    total_documents: int = Field(..., description="Total documents in index")
    total_chunks: int = Field(..., description="Total chunks in index")
    embedding_dimension: int = Field(..., description="Embedding dimension")
    embedding_model: str = Field(..., description="Embedding model name")
    llm_model: str = Field(..., description="LLM model name")
    last_updated: Optional[datetime] = Field(
        default=None,
        description="Last index update time",
    )


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(
        default=None,
        description="Detailed error information",
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Error timestamp",
    )


class FeedbackRequest(BaseModel):
    """Request model for feedback endpoint."""

    question: str = Field(..., description="Original question")
    answer: str = Field(..., description="Generated answer")
    rating: int = Field(
        ...,
        description="User rating (1-5)",
        ge=1,
        le=5,
    )
    comment: Optional[str] = Field(
        default=None,
        description="Optional comment",
        max_length=500,
    )


class FeedbackResponse(BaseModel):
    """Response model for feedback endpoint."""

    status: str = Field(default="received", description="Feedback status")
    message: str = Field(
        default="Thank you for your feedback!",
        description="Response message",
    )
