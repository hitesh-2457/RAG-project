"""Domain services for document ingestion and chunking."""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import os
import re

from ..models import Document, Chunk


class DocumentIngestor:
    """Service for ingesting documents from various sources."""

    def __init__(self):
        self.supported_formats: set = {'.txt', '.md', '.pdf', '.docx', '.html'}

    def ingest(self, source: str, **metadata) -> List[Document]:
        """
        Ingest a document from a file path or URL.

        Args:
            source: File path or URL to ingest
            **metadata: Additional metadata to attach

        Returns:
            List of Document objects
        """
        documents: List[Document] = []

        # Handle HuggingFace dataset sources
        if '/' in source or source.startswith('glue') or source.startswith('squad') or source.startswith('imdb'):
            # This is a dataset source - return empty list for file ingestion
            # Dataset ingestion is handled separately in RAGPipeline
            return documents

        # Handle file paths
        if os.path.isfile(source):
            ext = os.path.splitext(source)[1].lower()
            if ext not in self.supported_formats:
                raise ValueError(f"Unsupported file format: {ext}")

            content = self._read_file(source, ext)
            if content:
                documents.append(Document(
                    id=f"doc_{hash(source) % 10000}",
                    content=content,
                    source=source,
                    metadata={**metadata, "ingested_at": self._get_timestamp(), "source": source}
                ))
        elif self._is_url(source):
            # URL handling - fetch content
            content = self._fetch_url(source)
            if content:
                documents.append(Document(
                    id=f"doc_{hash(source) % 10000}",
                    content=content,
                    source=source,
                    metadata={**metadata, "ingested_at": self._get_timestamp()}
                ))
        else:
            # Direct text content
            documents.append(Document(
                id=f"doc_{hash(source) % 10000}",
                content=source,
                source="direct_text",
                metadata={**metadata, "ingested_at": self._get_timestamp()}
            ))

        return documents

    def _read_file(self, filepath: str, ext: str) -> Optional[str]:
        """Read content from a file based on extension."""
        try:
            if ext in ['.txt', '.md']:
                with open(filepath, 'r', encoding='utf-8') as f:
                    return f.read()
            elif ext == '.html':
                with open(filepath, 'r', encoding='utf-8') as f:
                    return f.read()
            elif ext == '.pdf':
                # Try to import PyPDF2 for PDF reading
                try:
                    import PyPDF2
                    with open(filepath, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        text = ''.join([page.extract_text() or '' for page in reader.pages])
                        return text
                except ImportError:
                    # Fallback: return placeholder
                    return f"[PDF content - install PyPDF2 to extract text from {filepath}]"
            elif ext == '.docx':
                # Try to import python-docx for DOCX reading
                try:
                    import docx
                    doc = docx.Document(filepath)
                    return '\n'.join([para.text for para in doc.paragraphs])
                except ImportError:
                    # Fallback: return placeholder
                    return f"[DOCX content - install python-docx to extract text from {filepath}]"
        except Exception as e:
            return f"[Error reading file: {str(e)}]"
        return None

    def _is_url(self, url: str) -> bool:
        """Check if string is a URL."""
        pattern = r'^https?://'
        return bool(re.match(pattern, url))

    def _fetch_url(self, url: str) -> Optional[str]:
        """Fetch content from a URL."""
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=10) as response:
                return response.read().decode('utf-8')
        except Exception as e:
            return f"[Error fetching URL: {str(e)}]"

    def _get_timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TextChunker:
    """Service for splitting text into manageable chunks."""

    def __init__(self, chunk_size: int = 600, overlap: int = 100):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target size of each chunk in characters
            overlap: Number of characters to overlap between chunks
        """
        if chunk_size < 10:
            raise ValueError("Chunk size must be at least 10")
        if overlap >= chunk_size:
            raise ValueError("Overlap must be less than chunk size")

        self.chunk_size: int = chunk_size
        self.overlap: int = overlap

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split a document into chunks.

        Args:
            document: Document to chunk

        Returns:
            List of Chunk objects
        """
        content = document.content
        chunks: List[Chunk] = []
        step = self.chunk_size - self.overlap

        for i in range(0, len(content), step):
            chunk_text = content[i:i + self.chunk_size]
            chunk = Chunk(
                id=f"{document.id}_chunk_{i // step}",
                content=chunk_text,
                document_id=document.id,
                start_index=i,
                end_index=min(i + self.chunk_size, len(content)),
                metadata={
                    **document.metadata,
                    "chunk_index": i // step,
                    "total_chunks": (len(content) + step - 1) // step
                }
            )
            chunks.append(chunk)

        return chunks

    def chunk_batch(self, documents: List[Document]) -> List[Chunk]:
        """
        Split multiple documents into chunks.

        Args:
            documents: List of documents to chunk

        Returns:
            List of Chunk objects
        """
        chunks: List[Chunk] = []
        for doc in documents:
            doc_chunks = self.chunk(doc)
            chunks.extend(doc_chunks)
        return chunks
