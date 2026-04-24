"""Semantic chunker using sentence-transformers for context-aware text splitting."""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from .ingestion import Document, Chunk


@dataclass
class SemanticChunkerConfig:
    """Configuration for semantic chunker."""
    model_name: str = "all-MiniLM-L6-v2"
    chunk_size: int = 600
    overlap: int = 100
    similarity_threshold: float = 0.7
    max_sentences_per_chunk: int = 10
    min_sentences_per_chunk: int = 1


class SemanticChunker:
    """
    Semantic chunker that uses sentence embeddings to split text at natural boundaries.

    This chunker uses sentence-transformers to compute embeddings for each sentence
    and groups sentences together based on semantic similarity, creating more coherent
    chunks compared to fixed-size splitting.
    """

    def __init__(
        self,
        chunk_size: int = 600,
        overlap: int = 100,
        similarity_threshold: float = 0.7,
        max_sentences_per_chunk: int = 10,
        min_sentences_per_chunk: int = 1,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the semantic chunker.

        Args:
            chunk_size: Target size of each chunk in characters
            overlap: Number of characters to overlap between chunks
            similarity_threshold: Minimum cosine similarity to merge sentences
            max_sentences_per_chunk: Maximum sentences in a single chunk
            min_sentences_per_chunk: Minimum sentences in a single chunk
            model_name: Sentence-transformers model to use
        """
        if chunk_size < 10:
            raise ValueError("Chunk size must be at least 10")
        if overlap >= chunk_size:
            raise ValueError("Overlap must be less than chunk size")
        if not (0 <= similarity_threshold <= 1):
            raise ValueError("Similarity threshold must be between 0 and 1")
        if max_sentences_per_chunk < 1:
            raise ValueError("Max sentences per chunk must be at least 1")
        if min_sentences_per_chunk < 1:
            raise ValueError("Min sentences per chunk must be at least 1")

        self.chunk_size: int = chunk_size
        self.overlap: int = overlap
        self.similarity_threshold: float = similarity_threshold
        self.max_sentences_per_chunk: int = max_sentences_per_chunk
        self.min_sentences_per_chunk: int = min_sentences_per_chunk
        self.model_name: str = model_name

        # Lazy load sentence-transformers to avoid import errors
        self._model = None

    def _get_model(self):
        """Load the sentence-transformers model (lazy loading)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(f"sentence-transformers/{self.model_name}")
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                ) from e
        return self._model

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using basic rules.

        This uses a heuristic approach to split on sentence boundaries
        while preserving the original text indices.
        """
        import re

        # Pattern to match sentence boundaries
        # Splits on . ! ? followed by space or end of string
        sentence_endings = r'(?<=[.!?])\s+(?=[A-Z"])'
        sentences = re.split(sentence_endings, text)

        # Filter empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def _compute_sentence_embeddings(self, sentences: List[str]) -> List[List[float]]:
        """Compute embeddings for a list of sentences."""
        model = self._get_model()
        return model.encode(sentences, convert_to_tensor=False, show_progress_bar=False).tolist()

    def _compute_cosine_similarity(self, emb1: List[float], emb2: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        import math

        dot_product = sum(a * b for a, b in zip(emb1, emb2))
        norm1 = math.sqrt(sum(a * a for a in emb1))
        norm2 = math.sqrt(sum(b * b for b in emb2))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split a document into semantically coherent chunks.

        Args:
            document: Document to chunk

        Returns:
            List of Chunk objects
        """
        content = document.content

        # Split into sentences
        sentences = self._split_into_sentences(content)

        if not sentences:
            return []

        # Compute embeddings for all sentences
        embeddings = self._compute_sentence_embeddings(sentences)

        # Group sentences into chunks based on similarity
        chunks = self._group_sentences_into_chunks(
            sentences, embeddings, document.id, content, document
        )

        return chunks

    def _group_sentences_into_chunks(
        self,
        sentences: List[str],
        embeddings: List[List[float]],
        document_id: str,
        full_text: str,
        document: Document = None
    ) -> List[Chunk]:
        """Group sentences into chunks based on semantic similarity."""
        chunks: List[Chunk] = []
        current_chunk_sentences: List[str] = []
        current_chunk_embeddings: List[List[float]] = []
        current_start_idx = 0

        for i, (sentence, embedding) in enumerate(zip(sentences, embeddings)):
            # Calculate sentence position in full text
            sentence_start = full_text.find(sentence, current_start_idx)
            sentence_end = sentence_start + len(sentence) if sentence_start >= 0 else current_start_idx + len(sentence)

            if not current_chunk_sentences:
                # First sentence in chunk
                current_chunk_sentences.append(sentence)
                current_chunk_embeddings.append(embedding)
                current_start_idx = sentence_start
            else:
                # Check similarity with last sentence in current chunk
                last_embedding = current_chunk_embeddings[-1]
                similarity = self._compute_cosine_similarity(embedding, last_embedding)

                # Check if we should add to current chunk or start new one
                should_add = (
                    similarity >= self.similarity_threshold and
                    len(current_chunk_sentences) < self.max_sentences_per_chunk and
                    len(' '.join(current_chunk_sentences + [sentence])) <= self.chunk_size
                )

                if should_add:
                    current_chunk_sentences.append(sentence)
                    current_chunk_embeddings.append(embedding)
                else:
                    # Finalize current chunk and start new one
                    chunk_text = ' '.join(current_chunk_sentences)
                    chunks.append(self._create_chunk(
                        current_chunk_sentences,
                        chunk_text,
                        current_start_idx,
                        sentence_start,
                        document_id,
                        len(chunks),
                        document
                    ))
                    current_chunk_sentences = [sentence]
                    current_chunk_embeddings = [embedding]
                    current_start_idx = sentence_start

        # Add final chunk
        if current_chunk_sentences:
            chunk_text = ' '.join(current_chunk_sentences)
            chunks.append(self._create_chunk(
                current_chunk_sentences,
                chunk_text,
                current_start_idx,
                len(full_text),
                document_id,
                len(chunks),
                document
            ))

        return chunks

    def _create_chunk(
        self,
        sentences: List[str],
        content: str,
        start_idx: int,
        end_idx: int,
        document_id: str,
        chunk_index: int,
        document: Document = None
    ) -> Chunk:
        """Create a Chunk object from sentences."""
        total_chunks = max(1, len(sentences) // self.min_sentences_per_chunk)

        # Build metadata with sources as a list
        chunk_metadata = {}

        if document:
            # Copy all metadata from document
            if document.metadata:
                chunk_metadata.update(document.metadata)

            # Handle sources as a list - append document source if present
            sources = chunk_metadata.get("sources", [])
            if document.source and document.source not in sources:
                sources.append(document.source)
            elif not sources and document.source:
                sources = [document.source]

            chunk_metadata["sources"] = sources

        # Add chunk-specific metadata
        chunk_metadata["chunk_index"] = chunk_index
        chunk_metadata["total_chunks"] = total_chunks
        chunk_metadata["sentence_count"] = len(sentences)
        chunk_metadata["chunk_type"] = "semantic"

        return Chunk(
            id=f"{document_id}_chunk_sem_{chunk_index}",
            content=content,
            document_id=document_id,
            start_index=start_idx,
            end_index=end_idx,
            metadata=chunk_metadata
        )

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
