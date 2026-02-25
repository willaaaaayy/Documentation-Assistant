"""
Build FAISS index from documentation.
Pipeline for downloading, parsing, chunking, and indexing documents.
"""

import argparse
import time
from pathlib import Path

from loguru import logger

from config import settings
from src.data.chunker import TextChunker
from src.data.cleaner import TextCleaner
from src.data.parser import DocumentationParser
from src.models.embeddings import EmbeddingModel
from src.retrieval.retriever import Retriever


def build_index(
    max_pages: int = 100,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    skip_download: bool = False,
    output_dir: str | Path = None,
) -> dict:
    """
    Build the FAISS index from documentation.
    
    Args:
        max_pages: Maximum pages to download
        chunk_size: Chunk size in tokens
        chunk_overlap: Chunk overlap in tokens
        skip_download: Skip download if documents exist
        output_dir: Output directory for index
        
    Returns:
        Dictionary with build statistics
    """
    start_time = time.time()
    stats = {
        "pages_downloaded": 0,
        "chunks_created": 0,
        "index_size": 0,
        "build_time_seconds": 0,
    }
    
    output_dir = Path(output_dir) if output_dir else settings.index_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Download and parse documentation
    logger.info("Step 1: Downloading and parsing documentation...")
    parser = DocumentationParser(
        base_url=settings.docs_base_url,
        output_dir=str(settings.raw_data_dir),
        rate_limit=settings.docs_rate_limit,
    )
    
    if skip_download and (settings.raw_data_dir / "documents.json").exists():
        logger.info("Skipping download, loading existing documents...")
        documents = parser.load_documents()
    else:
        documents = parser.crawl_documentation(
            max_pages=max_pages,
            follow_links=True,
        )
    
    stats["pages_downloaded"] = len(documents)
    logger.info(f"Downloaded {len(documents)} documents")
    
    if not documents:
        logger.error("No documents found. Cannot build index.")
        return stats
    
    # Step 2: Clean and chunk documents
    logger.info("Step 2: Cleaning and chunking documents...")
    cleaner = TextCleaner()
    chunker = TextChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    
    all_chunks = []
    for doc in documents:
        # Clean text
        cleaned = cleaner.clean(doc.content)
        
        # Chunk text
        chunks = chunker.chunk_text(
            text=cleaned.text,
            source_url=doc.url,
            title=doc.title,
            section=doc.section,
            metadata=doc.metadata,
        )
        all_chunks.extend(chunks)
    
    stats["chunks_created"] = len(all_chunks)
    logger.info(f"Created {len(all_chunks)} chunks")
    
    # Save chunks
    chunks_path = settings.processed_data_dir / "chunks.json"
    chunker.save_chunks(all_chunks, chunks_path)
    logger.info(f"Saved chunks to {chunks_path}")
    
    # Step 3: Generate embeddings and build index
    logger.info("Step 3: Generating embeddings and building index...")
    embedding_model = EmbeddingModel(
        model_name=settings.embedding_model_name,
        cache_dir=str(settings.models_cache_dir),
        device=settings.llm_device,
    )
    
    retriever = Retriever(
        embedding_model=embedding_model,
        top_k=settings.retrieval_top_k,
    )
    
    retriever.build_index_from_chunks(all_chunks, show_progress_bar=True)
    
    # Save index
    retriever.save_index(output_dir)
    logger.info(f"Saved index to {output_dir}")
    
    stats["index_size"] = retriever.index.index.ntotal
    stats["build_time_seconds"] = time.time() - start_time
    
    logger.info(f"Index built successfully in {stats['build_time_seconds']:.2f} seconds")
    logger.info(f"Stats: {stats}")
    
    return stats


def main():
    """Main entry point for index building."""
    parser = argparse.ArgumentParser(
        description="Build FAISS index from Hugging Face documentation"
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=100,
        help="Maximum pages to download",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size in tokens",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Chunk overlap in tokens",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download if documents exist",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for index",
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logger.add(
        "logs/build_index.log",
        rotation="10 MB",
        level="INFO",
    )
    
    stats = build_index(
        max_pages=args.max_pages,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        skip_download=args.skip_download,
        output_dir=args.output_dir,
    )
    
    print(f"\nBuild complete!")
    print(f"  Pages: {stats['pages_downloaded']}")
    print(f"  Chunks: {stats['chunks_created']}")
    print(f"  Index size: {stats['index_size']}")
    print(f"  Time: {stats['build_time_seconds']:.2f}s")


if __name__ == "__main__":
    main()
