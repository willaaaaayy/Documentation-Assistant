"""
Embedding model wrapper for text embeddings.
Uses sentence-transformers for efficient embedding generation.
"""

from pathlib import Path
from typing import Union

import numpy as np
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Wrapper for embedding models.
    
    Supports multilingual-e5 models for high-quality embeddings
    with efficient batch processing.
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        cache_dir: str | Path = "models_cache",
        device: str = "cpu",
        max_seq_length: int = 512,
        normalize_embeddings: bool = True,
    ):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence-transformers model
            cache_dir: Directory to cache the model
            device: Device to run the model on ('cpu', 'cuda', 'mps')
            max_seq_length: Maximum sequence length
            normalize_embeddings: Whether to normalize embeddings
        """
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.device = device
        self.max_seq_length = max_seq_length
        self.normalize_embeddings = normalize_embeddings
        
        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Load model
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(
            model_name,
            cache_folder=str(self.cache_dir),
            device=device,
        )
        self.model.max_seq_length = max_seq_length
        
        # Get embedding dimension
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.dimension}")

    def embed(
        self,
        texts: Union[str, list[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for processing
            show_progress_bar: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings (shape: [n_texts, dimension])
        """
        # Handle single text
        if isinstance(texts, str):
            texts = [texts]
        
        # Add prefix for E5 models (they expect "query: " or "passage: ")
        if "e5" in self.model_name.lower():
            texts = [f"passage: {text}" for text in texts]
        
        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a query.
        
        For E5 models, uses "query: " prefix for better retrieval.
        
        Args:
            query: Query text
            
        Returns:
            Query embedding (shape: [dimension])
        """
        # Add prefix for E5 models
        if "e5" in self.model_name.lower():
            query = f"query: {query}"
        
        embedding = self.model.encode(
            query,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        
        return embedding

    def embed_documents(
        self,
        documents: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """
        Generate embeddings for a list of documents.
        
        Args:
            documents: List of document texts
            batch_size: Batch size for processing
            show_progress_bar: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        return self.embed(
            documents,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

    def similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Similarity score (0-1)
        """
        # Normalize if not already normalized
        if not self.normalize_embeddings:
            embedding1 = embedding1 / np.linalg.norm(embedding1)
            embedding2 = embedding2 / np.linalg.norm(embedding2)
        
        return float(np.dot(embedding1, embedding2))

    def batch_similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Calculate similarity between a query and multiple documents.
        
        Args:
            query_embedding: Query embedding (shape: [dimension])
            document_embeddings: Document embeddings (shape: [n_docs, dimension])
            
        Returns:
            Array of similarity scores
        """
        # Normalize if not already normalized
        if not self.normalize_embeddings:
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
            document_embeddings = document_embeddings / np.linalg.norm(
                document_embeddings, axis=1, keepdims=True
            )
        
        return np.dot(document_embeddings, query_embedding)

    def get_model_info(self) -> dict:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "device": self.device,
            "normalize_embeddings": self.normalize_embeddings,
        }


def main():
    """Test the embedding model."""
    # Initialize model
    model = EmbeddingModel(device="cpu")
    
    print(f"Model info: {model.get_model_info()}")
    
    # Test single query
    query = "How to use pipeline for text classification?"
    query_embedding = model.embed_query(query)
    print(f"Query embedding shape: {query_embedding.shape}")
    
    # Test documents
    documents = [
        "The pipeline() function is the easiest way to use a pretrained model.",
        "Text classification assigns labels to text content.",
        "BertModel is a transformer model for various NLP tasks.",
    ]
    
    doc_embeddings = model.embed_documents(documents, show_progress_bar=False)
    print(f"Document embeddings shape: {doc_embeddings.shape}")
    
    # Calculate similarities
    similarities = model.batch_similarity(query_embedding, doc_embeddings)
    print(f"\nSimilarities to query '{query}':")
    for doc, sim in zip(documents, similarities):
        print(f"  {sim:.4f}: {doc[:50]}...")


if __name__ == "__main__":
    main()
