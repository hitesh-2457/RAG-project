"""Embeddable interface for domain entities."""
from typing import Protocol, List


class Embeddable(Protocol):
    """Protocol for objects that can be embedded."""

    @property
    def content(self) -> str:
        """Get the text content to embed."""
        ...

    @property
    def metadata(self) -> dict:
        """Get metadata associated with the content."""
        ...

    @property
    def id(self) -> str:
        """Get unique identifier."""
        ...