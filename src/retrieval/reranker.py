"""
Re-ranker for improving retrieval quality.
Uses cross-encoder models for more accurate relevance scoring.
"""

from typing import Optional

import numpy as np
from loguru import logger
from sentence_transformers import CrossEncoder


class ReRanker:
    """
    Re-ranker using cross-encoder models.
    
    Improves retrieval quality by re-scoring documents
    with a more accurate (but slower) model.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        cache_dir: str = "models_cache",
        max_length: int = 512,
        device: str = "cpu",
    ):
        """
        Initialize the re-ranker.
        
        Args:
            model_name: Name of the cross-encoder model
            cache_dir: Directory to cache the model
            max_length: Maximum sequence length
            device: Device to run on ('cpu', 'cuda')
        """
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.max_length = max_length
        self.device = device
        
        # Lazy load model
        self._model: Optional[CrossEncoder] = None
        
        logger.info(f"ReRanker initialized with {model_name}")

    def _load_model(self) -> None:
        """Load the cross-encoder model."""
        if self._model is not None:
            return
        
        logger.info(f"Loading cross-encoder model: {self.model_name}")
        
        self._model = CrossEncoder(
            self.model_name,
            max_length=self.max_length,
            device=self.device,
        )
        
        logger.info("Cross-encoder model loaded")

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Re-rank documents based on relevance to query.
        
        Args:
            query: Query text
            documents: List of document dictionaries with 'text' key
            top_k: Number of documents to return (None = all)
            
        Returns:
            Re-ranked list of documents with 'rerank_score' key
        """
        if not documents:
            return []
        
        # Load model if needed
        self._load_model()
        
        # Create query-document pairs
        pairs = [(query, doc.get("text", "")) for doc in documents]
        
        # Score pairs
        scores = self._model.predict(pairs)
        
        # Add scores to documents
        scored_docs = []
        for doc, score in zip(documents, scores):
            scored_doc = dict(doc)
            scored_doc["rerank_score"] = float(score)
            scored_docs.append(scored_doc)
        
        # Sort by rerank score (descending)
        scored_docs.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        # Limit to top_k
        if top_k is not None:
            scored_docs = scored_docs[:top_k]
        
        logger.debug(f"Re-ranked {len(documents)} documents, returning {len(scored_docs)}")
        
        return scored_docs

    def score(
        self,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """
        Score documents for relevance to query.
        
        Args:
            query: Query text
            documents: List of document texts
            
        Returns:
            List of relevance scores
        """
        if not documents:
            return []
        
        # Load model if needed
        self._load_model()
        
        # Create pairs and score
        pairs = [(query, doc) for doc in documents]
        scores = self._model.predict(pairs)
        
        return [float(s) for s in scores]

    def get_model_info(self) -> dict:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "device": self.device,
            "loaded": self._model is not None,
        }


def main():
    """Test the re-ranker."""
    # Create re-ranker
    reranker = ReRanker(device="cpu")
    
    # Sample query and documents
    query = "How do I use a pipeline for text classification?"
    
    documents = [
        {"text": "The pipeline() function is the easiest way to use a pretrained model for inference.", "title": "Pipelines"},
        {"text": "Text classification assigns labels to text content. You can use it for sentiment analysis.", "title": "Classification"},
        {"text": "BertModel is a transformer model that can be fine-tuned for various NLP tasks.", "title": "BERT"},
        {"text": "Token classification identifies entities in text, such as names or locations.", "title": "NER"},
        {"text": "Question answering models extract answers from a given context passage.", "title": "QA"},
    ]
    
    # Re-rank
    print(f"Query: {query}")
    print("\nOriginal order:")
    for i, doc in enumerate(documents):
        print(f"  {i+1}. {doc['title']}")
    
    reranked = reranker.rerank(query, documents, top_k=3)
    
    print("\nRe-ranked order:")
    for i, doc in enumerate(reranked):
        print(f"  {i+1}. [{doc['rerank_score']:.4f}] {doc['title']}")


if __name__ == "__main__":
    main()
