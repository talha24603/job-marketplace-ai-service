"""
api/workflow.py
---------------
FastAPI router for the LangGraph candidate ranking workflow.

Endpoints
---------
POST /jobs/{job_id}/workflow/start
    Starts a new workflow run for the specified job, invokes the graph until
    the Human Approval interrupt, and returns the ranked candidates together
    with a ``thread_id`` the client must use to resume.

POST /jobs/{job_id}/workflow/approve
    Resumes a paused workflow run by supplying the approved candidate IDs.
    Uses LangGraph's ``Command(resume=...)`` mechanism.
"""
from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, HTTPException, status
from langgraph.types import Command

from app.graph.workflow import app_graph
from app.schemas.ranking import CandidateRankResult
from app.schemas.workflow import (
    WorkflowApproveRequest,
    WorkflowApproveResponse,
    WorkflowStartResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# POST /jobs/{job_id}/workflow/start
# ---------------------------------------------------------------------------

@router.post(
    "/{job_id}/workflow/start",
    response_model=WorkflowStartResponse,
    summary="Start the candidate ranking workflow",
    description=(
        "Triggers the AI candidate ranking pipeline for the given job and "
        "pauses at the Human Approval step. Returns the ranked candidate list "
        "and a ``thread_id`` required to resume the workflow after HR review."
    ),
    tags=["Workflow"],
)
def start_workflow(job_id: str) -> WorkflowStartResponse:
    """
    Start a new workflow run for ``job_id``.
    """
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    logger.info("--------------------------------------------------")
    logger.info(f"[API] POST /jobs/{job_id}/workflow/start -> Initiating workflow run.")
    logger.info(f"[API] Generated Thread ID: '{thread_id}'")

    try:
        result = app_graph.invoke({"job_id": job_id}, config=config)
    except ValueError as exc:
        message = str(exc)
        logger.warning(f"[API] Start workflow failed for job_id='{job_id}': {message}")
        if "not found" in message:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=message,
            )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        )
    except Exception as exc:
        logger.exception(f"[API] Start workflow unexpected error for job_id='{job_id}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred while starting the workflow: {exc}",
        )

    # The graph pauses at interrupt() — the ranked candidates are surfaced via
    # the __interrupt__ key in the result dict.
    interrupt_payloads = result.get("__interrupt__", [])
    if not interrupt_payloads:
        logger.error(f"[API] Thread '{thread_id}': Graph finished without triggering interrupt.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Workflow completed without reaching the Human Approval step.",
        )

    raw_candidates: list[dict] = interrupt_payloads[0].value
    candidates = [CandidateRankResult(**c) for c in raw_candidates]

    logger.info(
        f"[API] Thread '{thread_id}' successfully paused at Human Approval. "
        f"Surfacing {len(candidates)} ranked candidate(s) to client."
    )
    logger.info("--------------------------------------------------")

    return WorkflowStartResponse(
        thread_id=thread_id,
        status="paused_for_approval",
        candidates=candidates,
    )


# ---------------------------------------------------------------------------
# POST /jobs/{job_id}/workflow/approve
# ---------------------------------------------------------------------------

@router.post(
    "/{job_id}/workflow/approve",
    response_model=WorkflowApproveResponse,
    summary="Resume the workflow with HR-approved candidates",
    description=(
        "Resumes a paused ranking workflow run identified by ``thread_id``. "
        "Supplies the HR-approved candidate IDs and advances the graph past "
        "the Human Approval node."
    ),
    tags=["Workflow"],
)
def approve_workflow(
    job_id: str,
    body: WorkflowApproveRequest,
) -> WorkflowApproveResponse:
    """
    Resume the paused workflow and record approved candidates.
    """
    config = {"configurable": {"thread_id": body.thread_id}}

    logger.info("--------------------------------------------------")
    logger.info(
        f"[API] POST /jobs/{job_id}/workflow/approve -> Resuming thread_id='{body.thread_id}'"
    )
    logger.info(f"[API] Submitted HR Approvals: {body.approved_candidates}")

    try:
        result = app_graph.invoke(
            Command(resume=body.approved_candidates),
            config=config,
        )
    except Exception as exc:
        logger.exception(f"[API] Approve workflow error for thread_id='{body.thread_id}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred while resuming the workflow: {exc}",
        )

    approved: list[str] = result.get("approved_candidates", body.approved_candidates)

    logger.info(
        f"[API] Thread '{body.thread_id}' resumed and completed human_approval_node. "
        f"Saved approved_candidates={approved}"
    )
    logger.info("--------------------------------------------------")

    return WorkflowApproveResponse(
        message="Candidate approvals recorded successfully.",
        thread_id=body.thread_id,
        status="approved",
        approved_candidates=approved,
    )
