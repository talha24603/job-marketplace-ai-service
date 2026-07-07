"""
api/ranking.py
---------------
POST /jobs/{job_id}/rank-candidates

Triggers the AI candidate ranking pipeline for a given job.
Returns candidates sorted by overall_score descending.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.ranking import CandidateRankResult
from app.services.candidate_ranking_service import CandidateRankingService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/{job_id}/rank-candidates",
    response_model=list[CandidateRankResult],
    summary="AI-rank all candidates who applied for a job",
    description=(
        "For each candidate who applied for the specified job, the system retrieves "
        "relevant resume chunks via vector search and asks the LLM to evaluate their "
        "fit against the job description. Results are returned sorted by "
        "overall_score descending. "
        "If a single candidate's evaluation fails, an `error` field is populated "
        "for that candidate and ranking continues for the rest."
    ),
    tags=["Ranking"],
)
def rank_candidates(
    job_id: str,
    db: Session = Depends(get_db),
) -> list[CandidateRankResult]:
    """
    **Path parameter**

    - `job_id` – primary key of the job to rank candidates for.

    **Response**

    A JSON array of ranked candidates, highest overall_score first.
    Each element contains:
    - `candidate_id`, `candidate_name`
    - `overall_score`, `technical_score`, `experience_score`,
      `project_score`, `education_score` (all 0–100)
    - `strengths`, `weaknesses` (lists of strings)
    - `recommendation` (one of: Strongly Recommend / Recommend / Neutral / Not Recommended)
    - `summary` (one-paragraph evaluation)
    - `error` (null unless the evaluation failed for this specific candidate)
    """
    logger.info(f"POST /jobs/{job_id}/rank-candidates")

    try:
        results = CandidateRankingService.rank(db=db, job_id=job_id)
    except ValueError as exc:
        message = str(exc)
        # Distinguish "not found" from "no applicants"
        if "not found" in message:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=message,
            )
        # No applicants
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        )
    except Exception:
        logger.exception(f"POST /jobs/{job_id}/rank-candidates: unexpected error.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during candidate ranking.",
        )

    logger.info(
        f"POST /jobs/{job_id}/rank-candidates: returning {len(results)} result(s)."
    )

    return results
