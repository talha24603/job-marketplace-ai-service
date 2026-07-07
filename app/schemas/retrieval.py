from typing import Any
from pydantic import BaseModel, Field


class RetrievalRequest(BaseModel):
    """Body accepted by POST /api/retrieve."""

    query: str = Field(
        ...,
        min_length=1,
        description="The recruiter's natural-language question or search term.",
        examples=["Who has the most experience with FastAPI and PostgreSQL?"],
    )

    candidate_ids: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "IDs of candidates to search. Must contain at least one entry. "
            "Retrieval is always scoped to this list — the full resume table "
            "is never searched."
        ),
        examples=[["uuid-1", "uuid-2", "uuid-3"]],
    )

    k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of chunks to return (1–50).",
    )


class RetrievedChunk(BaseModel):
    """A single ranked resume chunk returned by the retrieval layer."""

    content: str = Field(description="The raw text of the resume chunk.")
    metadata: dict[str, Any] = Field(
        description=(
            "Metadata attached to the chunk, including: "
            "section, resume_id, candidate_id, similarity_score, "
            "and any section-specific fields (company, role, institution, etc.)."
        )
    )


class RetrievalResponse(BaseModel):
    """Response envelope returned by POST /api/retrieve."""

    query: str = Field(description="The original query as received.")
    total: int = Field(description="Number of chunks returned.")
    chunks: list[RetrievedChunk] = Field(description="Ranked resume chunks, most relevant first.")
