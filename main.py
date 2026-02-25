"""
Main entry point for Documentation Assistant.
"""

import argparse
import sys

from loguru import logger


def run_api():
    """Run the FastAPI server."""
    import uvicorn
    from config import settings
    
    logger.info(f"Starting API server on {settings.api_host}:{settings.api_port}")
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=False,
    )


def run_ui():
    """Run the Gradio UI."""
    from src.ui.gradio_app import create_interface
    
    logger.info("Starting Gradio UI")
    interface = create_interface()
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )


def run_build_index(args):
    """Build the FAISS index."""
    from src.pipelines.build_index import build_index
    
    stats = build_index(
        max_pages=args.max_pages,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        skip_download=args.skip_download,
    )
    
    print(f"\nIndex built successfully!")
    print(f"  Pages: {stats['pages_downloaded']}")
    print(f"  Chunks: {stats['chunks_created']}")
    print(f"  Index size: {stats['index_size']}")


def run_evaluate():
    """Run evaluation."""
    from src.pipelines.evaluate import main as eval_main
    
    eval_main()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Documentation Assistant - RAG-based Q&A system"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # API command
    api_parser = subparsers.add_parser("api", help="Run the API server")
    
    # UI command
    ui_parser = subparsers.add_parser("ui", help="Run the Gradio UI")
    
    # Build index command
    build_parser = subparsers.add_parser("build-index", help="Build the FAISS index")
    build_parser.add_argument(
        "--max-pages",
        type=int,
        default=100,
        help="Maximum pages to download",
    )
    build_parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size in tokens",
    )
    build_parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Chunk overlap in tokens",
    )
    build_parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download if documents exist",
    )
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation")
    
    args = parser.parse_args()
    
    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
    )
    logger.add(
        "logs/app.log",
        rotation="10 MB",
        level="DEBUG",
    )
    
    if args.command == "api":
        run_api()
    elif args.command == "ui":
        run_ui()
    elif args.command == "build-index":
        run_build_index(args)
    elif args.command == "evaluate":
        run_evaluate()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
