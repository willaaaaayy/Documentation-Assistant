"""Tests for text chunker."""

import pytest

from src.data.chunker import TextChunk, TextChunker


class TestTextChunker:
    """Tests for TextChunker class."""

    def test_init(self):
        """Test chunker initialization."""
        chunker = TextChunker(chunk_size=512, chunk_overlap=50)
        assert chunker.chunk_size == 512
        assert chunker.chunk_overlap == 50

    def test_count_tokens(self):
        """Test token counting."""
        chunker = TextChunker()
        
        # Test simple text
        text = "Hello world"
        count = chunker.count_tokens(text)
        assert count > 0

    def test_chunk_text_simple(self):
        """Test simple text chunking."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=10)
        
        text = "This is a simple test. " * 20
        chunks = chunker.chunk_text(
            text=text,
            source_url="https://example.com",
            title="Test Document",
            section="test",
        )
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, TextChunk) for chunk in chunks)
        assert all(chunk.source_url == "https://example.com" for chunk in chunks)
        assert all(chunk.title == "Test Document" for chunk in chunks)

    def test_chunk_text_with_metadata(self):
        """Test chunking with metadata."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=10)
        
        text = "This is a test sentence. " * 10
        metadata = {"author": "test", "date": "2024-01-01"}
        
        chunks = chunker.chunk_text(
            text=text,
            source_url="https://example.com",
            title="Test",
            section="test",
            metadata=metadata,
        )
        
        assert len(chunks) > 0
        assert all(chunk.metadata == metadata for chunk in chunks)

    def test_chunk_text_short(self):
        """Test chunking short text."""
        chunker = TextChunker(chunk_size=512, chunk_overlap=50)
        
        text = "Short text."
        chunks = chunker.chunk_text(
            text=text,
            source_url="https://example.com",
            title="Test",
            section="test",
        )
        
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_chunk_text_empty(self):
        """Test chunking empty text."""
        chunker = TextChunker()
        
        chunks = chunker.chunk_text(
            text="",
            source_url="https://example.com",
            title="Test",
            section="test",
        )
        
        assert len(chunks) == 0

    def test_chunk_text_with_code_blocks(self):
        """Test chunking text with code blocks."""
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)
        
        text = """
        Here is some code:
        
        ```python
        def hello():
            print("Hello, world!")
        ```
        
        And more text after the code block.
        """
        
        chunks = chunker.chunk_text(
            text=text,
            source_url="https://example.com",
            title="Test",
            section="test",
        )
        
        assert len(chunks) > 0

    def test_chunk_indices(self):
        """Test that chunk indices are correct."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        
        text = "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five."
        chunks = chunker.chunk_text(
            text=text,
            source_url="https://example.com",
            title="Test",
            section="test",
        )
        
        # Check indices
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i
        
        # Check total
        for chunk in chunks:
            assert chunk.total_chunks == len(chunks)


class TestTextChunk:
    """Tests for TextChunk dataclass."""

    def test_create_chunk(self):
        """Test creating a TextChunk."""
        chunk = TextChunk(
            chunk_id="test_0",
            text="Test text",
            source_url="https://example.com",
            title="Test",
            section="test",
            chunk_index=0,
            total_chunks=1,
            token_count=5,
        )
        
        assert chunk.chunk_id == "test_0"
        assert chunk.text == "Test text"
        assert chunk.token_count == 5
