"""
Retriever for RAG pipeline.
Combines embedding model and FAISS index for document retrieval.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from src.data.chunker import TextChunk
from src.models.embeddings import EmbeddingModel
from src.retrieval.index import FAISSIndex


@dataclass
class RetrievedDocument:
    """Represents a retrieved document with score."""

    chunk_id: str
    text: str
    score: float
    source_url: str
    title: str
    section: str
    metadata: dict


class Retriever:
    """
    Document retriever combining embeddings and FAISS index.
    
    Handles query embedding and similarity search.
    """

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        index: Optional[FAISSIndex] = None,
        top_k: int = 5,
        min_score: float = 0.0,
    ):
        """
        Initialize the retriever.
        
        Args:
            embedding_model: Embedding model instance
            index: FAISS index instance
            top_k: Number of documents to retrieve
            min_score: Minimum similarity score threshold
        """
        self.embedding_model = embedding_model
        self.index = index
        self.top_k = top_k
        self.min_score = min_score

    def set_embedding_model(self, model: EmbeddingModel) -> None:
        """Set the embedding model."""
        self.embedding_model = model

    def set_index(self, index: FAISSIndex) -> None:
        """Set the FAISS index."""
        self.index = index

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievedDocument]:
        """
        Retrieve documents for a query.
        
        Args:
            query: Query text
            top_k: Override default top_k
            
        Returns:
            List of RetrievedDocument objects
        """
        if self.embedding_model is None:
            raise ValueError("Embedding model not set")
        if self.index is None:
            raise ValueError("FAISS index not set")
        
        top_k = top_k or self.top_k
        
        # Embed query
        query_embedding = self.embedding_model.embed_query(query)
        
        # Search index
        doc_ids, scores, metadatas = self.index.search(query_embedding, k=top_k)
        
        # Build results
        results = []
        for doc_id, score, metadata in zip(doc_ids, scores, metadatas):
            if score >= self.min_score:
                results.append(RetrievedDocument(
                    chunk_id=doc_id,
                    text=metadata.get("text", ""),
                    score=score,
                    source_url=metadata.get("source_url", ""),
                    title=metadata.get("title", ""),
                    section=metadata.get("section", ""),
                    metadata=metadata,
                ))
        
        logger.debug(f"Retrieved {len(results)} documents for query: {query[:50]}...")
        
        return results

    def retrieve_with_embeddings(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
    ) -> list[RetrievedDocument]:
        """
        Retrieve documents using pre-computed query embedding.
        
        Args:
            query_embedding: Pre-computed query embedding
            top_k: Override default top_k
            
        Returns:
            List of RetrievedDocument objects
        """
        if self.index is None:
            raise ValueError("FAISS index not set")
        
        top_k = top_k or self.top_k
        
        # Search index
        doc_ids, scores, metadatas = self.index.search(query_embedding, k=top_k)
        
        # Build results
        results = []
        for doc_id, score, metadata in zip(doc_ids, scores, metadatas):
            if score >= self.min_score:
                results.append(RetrievedDocument(
                    chunk_id=doc_id,
                    text=metadata.get("text", ""),
                    score=score,
                    source_url=metadata.get("source_url", ""),
                    title=metadata.get("title", ""),
                    section=metadata.get("section", ""),
                    metadata=metadata,
                ))
        
        return results

    def build_index_from_chunks(
        self,
        chunks: list[TextChunk],
        show_progress_bar: bool = True,
    ) -> None:
        """
        Build FAISS index from text chunks.
        
        Args:
            chunks: List of TextChunk objects
            show_progress_bar: Whether to show progress bar
        """
        if self.embedding_model is None:
            raise ValueError("Embedding model not set")
        
        # Extract texts and metadata
        texts = [chunk.text for chunk in chunks]
        doc_ids = [chunk.chunk_id for chunk in chunks]
        metadata = [
            {
                "text": chunk.text,
                "source_url": chunk.source_url,
                "title": chunk.title,
                "section": chunk.section,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.token_count,
            }
            for chunk in chunks
        ]
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_model.embed_documents(
            texts,
            show_progress_bar=show_progress_bar,
        )
        
        # Create or clear index
        if self.index is None:
            self.index = FAISSIndex(dimension=self.embedding_model.dimension)
        else:
            self.index.clear()
        
        # Add to index
        self.index.add(embeddings, doc_ids, metadata)
        
        logger.info(f"Built index with {len(chunks)} chunks")

    def save_index(self, path: str | Path) -> None:
        """
        Save the FAISS index to disk.
        
        Args:
            path: Directory path to save to
        """
        if self.index is None:
            raise ValueError("No index to save")
        
        self.index.save(path)
        logger.info(f"Saved index to {path}")

    def load_index(self, path: str | Path) -> None:
        """
        Load the FAISS index from disk.
        
        Args:
            path: Directory path to load from
        """
        self.index = FAISSIndex.load(path)
        logger.info(f"Loaded index from {path}")

    def get_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        max_tokens: int = 2000,
    ) -> tuple[str, list[RetrievedDocument]]:
        """
        Get context for RAG generation.
        
        Returns concatenated text from retrieved documents,
        limited by token count.
        
        Args:
            query: Query text
            top_k: Override default top_k
            max_tokens: Maximum tokens in context
            
        Returns:
            Tuple of (context_text, retrieved_documents)
        """
        documents = self.retrieve(query, top_k=top_k)
        
        # Build context with token limit
        context_parts = []
        total_tokens = 0
        
        for doc in documents:
            # Estimate tokens (rough: 1 token ~ 4 chars)
            doc_tokens = len(doc.text) // 4
            
            if total_tokens + doc_tokens > max_tokens:
                break
            
            context_parts.append(f"[{doc.title}]\n{doc.text}")
            total_tokens += doc_tokens
        
        context = "\n\n---\n\n".join(context_parts)
        
        return context, documents[:len(context_parts)]


def main():
    """Test the retriever."""
    # Create embedding model
    embedding_model = EmbeddingModel(device="cpu")
    
    # Create retriever
    retriever = Retriever(
        embedding_model=embedding_model,
        top_k=3,
    )
    
    # Create sample chunks
    chunks = [
        TextChunk(
            chunk_id="doc_1",
            text="The pipeline() function is the easiest way to use a pretrained model for inference.",
            source_url="https://example.com/docs/pipeline",
            title="Using Pipelines",
            section="quickstart",
            chunk_index=0,
            total_chunks=1,
            token_count=20,
        ),
        TextChunk(
            chunk_id="doc_2",
            text="Text classification assigns labels to text content. You can use it for sentiment analysis.",
            source_url="https://example.com/docs/classification",
            title="Text Classification",
            section="tasks",
            chunk_index=0,
            total_chunks=1,
            token_count=18,
        ),
        TextChunk(
            chunk_id="doc_3",
            text="BertModel is a transformer model that can be fine-tuned for various NLP tasks.",
            source_url="https://example.com/docs/bert",
            title="BERT Model",
            section="models",
            chunk_index=0,
            total_chunks=1,
            token_count=16,
        ),
    ]
    
    # Build index
    retriever.build_index_from_chunks(chunks, show_progress_bar=False)
    
    # Test retrieval
    query = "How do I use a pipeline for text classification?"
    results = retriever.retrieve(query)
    
    print(f"Query: {query}")
    print(f"\nRetrieved {len(results)} documents:")
    for doc in results:
        print(f"  [{doc.score:.4f}] {doc.title}: {doc.text[:60]}...")
    
    # Test context generation
    context, docs = retriever.get_context(query, max_tokens=100)
    print(f"\nContext ({len(context)} chars):")
    print(context)


if __name__ == "__main__":
    main()
