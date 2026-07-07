from pydantic import BaseModel, Field


class RAGRequest(BaseModel):
    """Body accepted by POST /rag/query."""

    question: str = Field(
        ...,
        min_length=1,
        description="The recruiter's natural-language question about the applicants.",
        examples=["Which applicant has the most FastAPI experience?"],
    )

    candidate_ids: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "IDs of candidates whose resumes should be searched. "
            "Must contain at least one entry."
        ),
        examples=[["uuid-1", "uuid-2", "uuid-3"]],
    )

    k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of resume chunks to retrieve before sending to the LLM.",
    )


class SourceReference(BaseModel):
    """Lightweight pointer to the resume chunk that backed the answer."""

    candidate_id: str | None = Field(
        description="ID of the candidate this chunk belongs to."
    )
    section: str | None = Field(
        description="Resume section the chunk was taken from (e.g. experience, skills).",
        default=None,
    )


class RAGResponse(BaseModel):
    """Response envelope returned by POST /rag/query."""

    answer: str = Field(description="LLM-generated answer grounded in the retrieved chunks.")
    sources: list[SourceReference] = Field(
        description="Metadata references for the chunks used to generate the answer.",
        default_factory=list,
    )
