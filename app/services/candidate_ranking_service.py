"""
candidate_ranking_service.py
-----------------------------
Orchestrator for the AI Candidate Ranking pipeline.

For a given job_id it:
  1. Loads the Job description from the database.
  2. Loads all candidate IDs who applied for that job.
  3. Iterates over candidates one at a time:
       a. Retrieves the top-5 most relevant resume chunks via RetrievalService.
       b. Calls CandidateEvaluationService to get an LLM-based score.
       c. Handles per-candidate errors gracefully (never aborts the whole run).
  4. Sorts results by overall_score descending.
  5. Returns the ranked list.

Design notes
------------
* One LLM call per candidate — no batching, no agents.
* Vector search is used only to surface relevant context; the LLM makes
  the final scoring decision.
* All errors are surfaced per-candidate via the `error` field; the
  orchestrator never propagates individual failures to the caller.

Future extension points:
- Cache evaluations: call RankingRepository.get_cached_evaluation() before
  hitting the LLM; save with RankingRepository.save_evaluation() after.
- Add reranking: insert a reranker between RetrievalService and
  CandidateEvaluationService without touching this orchestrator's interface.
- Add interview question generation: call a new InterviewQuestionService
  after evaluation and merge the output into CandidateRankResult.
- Replace CandidateEvaluationService: swap any LLM provider without
  changing this class.
"""
import logging

from sqlalchemy.orm import Session

from app.schemas.ranking import CandidateRankResult
from app.services.candidate_evaluation_service import CandidateEvaluationService
from app.services.ranking_repository import RankingRepository
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

# Number of resume chunks to retrieve per candidate.
_RETRIEVAL_K = 5


class CandidateRankingService:
    """
    Orchestrates the full ranking pipeline for a single job.

    Usage
    -----
    results = CandidateRankingService.rank(db=db, job_id=1)
    # results is sorted by overall_score descending.
    """

    @staticmethod
    def rank(db: Session, job_id: str) -> list[CandidateRankResult]:
        """
        Rank all candidates who applied for the given job.

        Args:
            db:     Active SQLAlchemy session.
            job_id: Primary key of the job to rank candidates for.

        Returns:
            A list of CandidateRankResult objects sorted by overall_score
            descending.  Never raises — per-candidate failures are captured
            in the `error` field of the result.

        Raises:
            ValueError: If the job is not found or has no applicants.
                        (These are pre-conditions the API layer should check.)
        """
        # ------------------------------------------------------------------ #
        # Step 1 – Load the job
        # ------------------------------------------------------------------ #
        job = RankingRepository.get_job_by_id(db, job_id)
        if job is None:
            raise ValueError(f"Job with id='{job_id}' not found.")

        # ------------------------------------------------------------------ #
        # Step 2 – Load applicant candidate IDs
        # ------------------------------------------------------------------ #
        candidate_ids = RankingRepository.get_applicant_ids(db, job_id)
        if not candidate_ids:
            raise ValueError(f"No applicants found for job_id={job_id}.")

        logger.info(
            f"CandidateRankingService: ranking {len(candidate_ids)} candidate(s) "
            f"for job_id={job_id} ('{job.title}')."
        )

        # ------------------------------------------------------------------ #
        # Step 3 – Evaluate each candidate
        # ------------------------------------------------------------------ #
        results: list[CandidateRankResult] = []

        for candidate_id in candidate_ids:
            result = _evaluate_candidate(
                db=db,
                candidate_id=candidate_id,
                job_description=job.details,
            )
            results.append(result)

        # ------------------------------------------------------------------ #
        # Step 4 – Sort by overall_score descending
        # ------------------------------------------------------------------ #
        results.sort(key=lambda r: r.overall_score, reverse=True)

        logger.info(
            f"CandidateRankingService: ranking complete for job_id={job_id}. "
            f"Top candidate score: "
            f"{results[0].overall_score if results else 'N/A'}."
        )

        return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _evaluate_candidate(
    db: Session,
    candidate_id: str,
    job_description: str,
) -> CandidateRankResult:
    """
    Run the retrieve → evaluate pipeline for a single candidate.

    This function never raises.  All failures are captured and returned
    as a CandidateRankResult with `error` populated and scores zeroed.
    """
    # Fetch display name (best-effort — falls back to candidate_id)
    profile = RankingRepository.get_candidate_profile(db, candidate_id)
    candidate_name = profile.name if profile else candidate_id

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    try:
        documents = RetrievalService.retrieve(
            db=db,
            query=job_description,
            candidate_ids=[candidate_id],
            k=_RETRIEVAL_K,
        )
    except Exception:
        logger.exception(
            f"CandidateRankingService: retrieval failed for candidate={candidate_id}."
        )
        return CandidateRankResult(
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            overall_score=0,
            recommendation="Insufficient Information",
            summary="Retrieval failed for this candidate.",
            error="Resume retrieval failed unexpectedly.",
        )

    # ------------------------------------------------------------------ #
    # Early-exit: no indexed resume chunks found
    # ------------------------------------------------------------------ #
    if not documents:
        logger.info(
            f"CandidateRankingService: no resume chunks found for "
            f"candidate={candidate_id} — skipping LLM."
        )
        return CandidateRankResult(
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            overall_score=0,
            recommendation="Insufficient Information",
            summary="No indexed resume data found for this candidate.",
        )

    # ------------------------------------------------------------------ #
    # LLM evaluation
    # ------------------------------------------------------------------ #
    try:
        evaluation = CandidateEvaluationService.evaluate(
            job_description=job_description,
            documents=documents,
        )
    except Exception:
        logger.exception(
            f"CandidateRankingService: LLM evaluation failed for "
            f"candidate={candidate_id}."
        )
        return CandidateRankResult(
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            overall_score=0,
            recommendation="Insufficient Information",
            summary="LLM evaluation failed for this candidate.",
            error="Candidate evaluation failed. See server logs for details.",
        )

    # ------------------------------------------------------------------ #
    # Build and return the result
    # ------------------------------------------------------------------ #
    return CandidateRankResult(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        overall_score=evaluation.overall_score,
        technical_score=evaluation.technical_score,
        experience_score=evaluation.experience_score,
        project_score=evaluation.project_score,
        education_score=evaluation.education_score,
        strengths=evaluation.strengths,
        weaknesses=evaluation.weaknesses,
        recommendation=evaluation.recommendation,
        summary=evaluation.summary,
    )
