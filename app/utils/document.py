"""
document.py
-----------
Lightweight drop-in for the Document class previously imported from langchain-core.

Provides the same interface (`page_content` + `metadata`) used across the
codebase without pulling in any external dependencies.
"""
from dataclasses import dataclass, field


@dataclass
class Document:
    """
    A plain text chunk with associated metadata.

    Attributes:
        page_content: The raw text of the chunk.
        metadata:     Arbitrary key/value pairs (section, candidate_id, etc.)
    """
    page_content: str
    metadata: dict = field(default_factory=dict)
