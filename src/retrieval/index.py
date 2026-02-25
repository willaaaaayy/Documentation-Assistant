"""
FAISS index for efficient similarity search.
Manages vector storage and retrieval.
"""

import json
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from loguru import logger


class FAISSIndex:
    """
    FAISS index manager for document embeddings.
    
    Supports adding, searching, and persisting embeddings.
    """

    def __init__(
        self,
        dimension: int = 384,
        index_type: str = "flat",
        metric: str = "ip",  # inner product (cosine similarity for normalized vectors)
    ):
        """
        Initialize the FAISS index.
        
        Args:
            dimension: Embedding dimension
            index_type: Type of index ('flat', 'ivf')
            metric: Distance metric ('ip' for inner product, 'l2' for Euclidean)
        """
        self.dimension = dimension
        self.index_type = index_type
        self.metric = metric
        
        # Create index
        if metric == "ip":
            self.index = faiss.IndexFlatIP(dimension)
        else:
            self.index = faiss.IndexFlatL2(dimension)
        
        # Metadata storage
        self.doc_ids: list[str] = []
        self.doc_metadata: dict[str, dict] = {}
        
        logger.info(f"Created FAISS index: dimension={dimension}, type={index_type}, metric={metric}")

    def add(
        self,
        embeddings: np.ndarray,
        doc_ids: list[str],
        metadata: Optional[list[dict]] = None,
    ) -> None:
        """
        Add embeddings to the index.
        
        Args:
            embeddings: Embeddings array (shape: [n_docs, dimension])
            doc_ids: List of document IDs
            metadata: Optional list of metadata dictionaries
        """
        # Validate inputs
        if len(embeddings) != len(doc_ids):
            raise ValueError("Number of embeddings must match number of doc_ids")
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} != index dimension {self.dimension}")
        
        # Ensure float32 type
        embeddings = embeddings.astype(np.float32)
        
        # Add to index
        self.index.add(embeddings)
        
        # Store metadata
        start_idx = len(self.doc_ids)
        for i, doc_id in enumerate(doc_ids):
            self.doc_ids.append(doc_id)
            if metadata and i < len(metadata):
                self.doc_metadata[doc_id] = metadata[i]
        
        logger.info(f"Added {len(doc_ids)} embeddings to index (total: {self.index.ntotal})")

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
    ) -> tuple[list[str], list[float], list[dict]]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding (shape: [dimension])
            k: Number of results to return
            
        Returns:
            Tuple of (doc_ids, scores, metadata)
        """
        # Ensure correct shape
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Ensure float32 type
        query_embedding = query_embedding.astype(np.float32)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        # Extract results
        results_ids = []
        results_scores = []
        results_metadata = []
        
        for i, idx in enumerate(indices[0]):
            if idx < len(self.doc_ids):
                doc_id = self.doc_ids[idx]
                results_ids.append(doc_id)
                results_scores.append(float(scores[0][i]))
                results_metadata.append(self.doc_metadata.get(doc_id, {}))
        
        return results_ids, results_scores, results_metadata

    def batch_search(
        self,
        query_embeddings: np.ndarray,
        k: int = 5,
    ) -> list[tuple[list[str], list[float], list[dict]]]:
        """
        Search for multiple queries at once.
        
        Args:
            query_embeddings: Query embeddings (shape: [n_queries, dimension])
            k: Number of results per query
            
        Returns:
            List of (doc_ids, scores, metadata) tuples
        """
        # Ensure float32 type
        query_embeddings = query_embeddings.astype(np.float32)
        
        # Search
        scores, indices = self.index.search(query_embeddings, k)
        
        # Extract results for each query
        results = []
        for q_idx in range(len(query_embeddings)):
            results_ids = []
            results_scores = []
            results_metadata = []
            
            for i, idx in enumerate(indices[q_idx]):
                if idx < len(self.doc_ids):
                    doc_id = self.doc_ids[idx]
                    results_ids.append(doc_id)
                    results_scores.append(float(scores[q_idx][i]))
                    results_metadata.append(self.doc_metadata.get(doc_id, {}))
            
            results.append((results_ids, results_scores, results_metadata))
        
        return results

    def save(self, path: str | Path) -> None:
        """
        Save the index and metadata to disk.
        
        Args:
            path: Directory path to save to
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = path / "index.faiss"
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        metadata_path = path / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({
                "dimension": self.dimension,
                "index_type": self.index_type,
                "metric": self.metric,
                "doc_ids": self.doc_ids,
                "doc_metadata": self.doc_metadata,
            }, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved index to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "FAISSIndex":
        """
        Load an index from disk.
        
        Args:
            path: Directory path to load from
            
        Returns:
            FAISSIndex instance
        """
        path = Path(path)
        
        # Load metadata
        metadata_path = path / "metadata.json"
        with open(metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Create instance
        instance = cls(
            dimension=data["dimension"],
            index_type=data["index_type"],
            metric=data["metric"],
        )
        
        # Load FAISS index
        index_path = path / "index.faiss"
        instance.index = faiss.read_index(str(index_path))
        
        # Restore metadata
        instance.doc_ids = data["doc_ids"]
        instance.doc_metadata = data["doc_metadata"]
        
        logger.info(f"Loaded index from {path} ({instance.index.ntotal} vectors)")
        
        return instance

    def get_doc_by_id(self, doc_id: str) -> Optional[dict]:
        """
        Get document metadata by ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Metadata dictionary or None
        """
        return self.doc_metadata.get(doc_id)

    def get_stats(self) -> dict:
        """
        Get index statistics.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "metric": self.metric,
            "total_docs": len(self.doc_ids),
        }

    def clear(self) -> None:
        """Clear the index."""
        # Recreate index
        if self.metric == "ip":
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)
        
        self.doc_ids = []
        self.doc_metadata = {}
        
        logger.info("Index cleared")


def main():
    """Test the FAISS index."""
    # Create index
    index = FAISSIndex(dimension=384)
    
    # Create sample embeddings
    np.random.seed(42)
    embeddings = np.random.randn(10, 384).astype(np.float32)
    # Normalize for cosine similarity
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Add to index
    doc_ids = [f"doc_{i}" for i in range(10)]
    metadata = [{"text": f"Document {i}", "source": f"source_{i}"} for i in range(10)]
    
    index.add(embeddings, doc_ids, metadata)
    
    print(f"Index stats: {index.get_stats()}")
    
    # Search
    query = embeddings[0]  # Use first embedding as query
    doc_ids, scores, metas = index.search(query, k=3)
    
    print("\nSearch results:")
    for doc_id, score, meta in zip(doc_ids, scores, metas):
        print(f"  {score:.4f}: {doc_id} - {meta.get('text')}")
    
    # Save and load
    index.save("data/index/test")
    loaded_index = FAISSIndex.load("data/index/test")
    print(f"\nLoaded index stats: {loaded_index.get_stats()}")


if __name__ == "__main__":
    main()
