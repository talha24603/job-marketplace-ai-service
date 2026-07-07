"""
schemas/ranking.py
------------------
Pydantic schemas for the AI Candidate Ranking pipeline.

CandidateEvaluation  — the structured output produced by the LLM.
CandidateRankResult  — the public response object returned by the API,
                       which merges candidate identity with the evaluation.
"""
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------

class CandidateEvaluation(BaseModel):
    """
    Structured evaluation returned by the LLM for a single candidate.

    All scores are integers in the range [0, 100].

    Future extension points:
    - Add interview_questions: list[str] when interview generation is added.
    - Add rerank_score: float when a reranker step is inserted.
    """

    overall_score: int = Field(..., ge=0, le=100)
    technical_score: int = Field(..., ge=0, le=100)
    experience_score: int = Field(..., ge=0, le=100)
    project_score: int = Field(..., ge=0, le=100)
    education_score: int = Field(..., ge=0, le=100)

    strengths: list[str]
    weaknesses: list[str]

    recommendation: str = Field(
        ...,
        description=(
            "One of: 'Strongly Recommend', 'Recommend', "
            "'Neutral', 'Not Recommended'."
        ),
    )

    summary: str = Field(..., description="One-paragraph narrative evaluation.")


# ---------------------------------------------------------------------------
# API response schema
# ---------------------------------------------------------------------------

class CandidateRankResult(BaseModel):
    """
    Public response object for a single ranked candidate.

    Merges candidate identity (id, name) with their LLM evaluation.
    The `error` field is populated only when the evaluation failed for
    this specific candidate; the rest of the fields default to safe values.
    """

    candidate_id: str
    candidate_name: str

    overall_score: int = Field(default=0, ge=0, le=100)
    technical_score: int = Field(default=0, ge=0, le=100)
    experience_score: int = Field(default=0, ge=0, le=100)
    project_score: int = Field(default=0, ge=0, le=100)
    education_score: int = Field(default=0, ge=0, le=100)

    strengths: list[str] = []
    weaknesses: list[str] = []

    recommendation: str = ""
    summary: str = ""

    # Populated only when evaluation could not be completed for this candidate.
    error: Optional[str] = None
