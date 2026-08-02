"""
graph/nodes.py
--------------
Node functions for the candidate ranking LangGraph workflow.

Nodes
-----
ranking_node        : Calls CandidateRankingService and stores ranked results
                      in the graph state.
human_approval_node : Pauses the workflow via interrupt(), forwards ranked
                      candidates to the caller, then stores the HR-approved
                      candidate IDs upon resume.
"""
from __future__ import annotations

import logging

from app.db.session import SessionLocal
from app.graph.state import RankingState
from app.services.candidate_ranking_service import CandidateRankingService

from langgraph.types import interrupt

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ranking node
# ---------------------------------------------------------------------------

def ranking_node(state: RankingState) -> dict:
    """
    Execute the AI candidate ranking pipeline for the job specified in state.

    Obtains its own database session so the node is self-contained and
    compatible with LangGraph's synchronous execution model.  The session is
    always closed in the finally block to prevent connection leaks.

    Args:
        state: Current graph state containing ``job_id``.

    Returns:
        Partial state update with ``ranked_candidates`` populated.
    """
    job_id: str = state["job_id"]
    logger.info("==================================================")
    logger.info(f"[LANGGRAPH NODE: ranking_node] Starting execution for job_id='{job_id}'")
    logger.info(f"[LANGGRAPH NODE: ranking_node] Input State: {dict(state)}")

    db = SessionLocal()
    try:
        ranked = CandidateRankingService.rank(db=db, job_id=job_id)
    finally:
        db.close()

    # Serialize to plain dicts so checkpointers can store state cleanly.
    ranked_dicts = [candidate.model_dump() for candidate in ranked]

    logger.info(
        f"[LANGGRAPH NODE: ranking_node] Evaluation complete. Ranked {len(ranked_dicts)} candidate(s):"
    )
    for idx, c in enumerate(ranked_dicts, start=1):
        logger.info(
            f"   #{idx} Candidate: id='{c.get('candidate_id')}', name='{c.get('candidate_name')}', "
            f"overall_score={c.get('overall_score')}, recommendation='{c.get('recommendation')}'"
        )

    logger.info(f"[LANGGRAPH NODE: ranking_node] Returning state update: {{'ranked_candidates': <{len(ranked_dicts)} items>}}")
    logger.info("==================================================")

    return {"ranked_candidates": ranked_dicts}


# ---------------------------------------------------------------------------
# Human approval node
# ---------------------------------------------------------------------------

def human_approval_node(state: RankingState) -> dict:
    """
    Pause the workflow and wait for HR to approve a subset of candidates.

    Calls ``interrupt()`` with the ranked candidate list. LangGraph saves
    the state and pauses execution. When resumed via ``Command(resume=...)``,
    execution continues right after ``interrupt()``.
    """
    ranked_candidates: list[dict] = state.get("ranked_candidates", [])

    logger.info("==================================================")
    logger.info("[LANGGRAPH NODE: human_approval_node] Entered node.")
    logger.info(
        f"[LANGGRAPH NODE: human_approval_node] Current State: "
        f"job_id='{state.get('job_id')}', ranked_candidates_count={len(ranked_candidates)}"
    )
    logger.info(
        f"[LANGGRAPH NODE: human_approval_node] Calling interrupt(). "
        f"Pausing workflow and sending {len(ranked_candidates)} candidate(s) to caller for HR approval..."
    )
    logger.info("==================================================")

    # Pause workflow here and wait for Command(resume=approved_ids)
    approved_candidates: list[str] = interrupt(ranked_candidates)

    logger.info("==================================================")
    logger.info("[LANGGRAPH NODE: human_approval_node] RESUMED after HR approval!")
    logger.info(f"[LANGGRAPH NODE: human_approval_node] Received approved_candidates from Command(resume=...): {approved_candidates}")
    logger.info(f"[LANGGRAPH NODE: human_approval_node] Returning state update: {{'approved_candidates': {approved_candidates}}}")
    logger.info("==================================================")

    return {"approved_candidates": approved_candidates}
