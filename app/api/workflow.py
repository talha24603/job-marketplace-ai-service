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

GET /jobs/{job_id}/workflow/{thread_id}/email-results
    Retrieves the email invitation delivery results for a given workflow thread.
"""
from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, HTTPException, status
from langgraph.types import Command

from app.graph.workflow import app_graph
from app.schemas.ranking import CandidateRankResult
from app.schemas.workflow import (
    EmailResult,
    WorkflowApproveRequest,
    WorkflowApproveResponse,
    WorkflowEmailResultsResponse,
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

    The graph executes the ranking node synchronously, then pauses at the
    Human Approval interrupt.  The caller receives:
    - ``thread_id``   — opaque run identifier; pass this to the approve endpoint.
    - ``candidates``  — ranked list ready for HR review.
    - ``status``      — always ``"paused_for_approval"`` at this point.
    """
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = app_graph.invoke({"job_id": job_id}, config=config)
    except ValueError as exc:
        message = str(exc)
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
        logger.exception("Unexpected error while starting workflow for job_id='%s'", job_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred while starting the workflow: {exc}",
        )

    # The graph pauses at interrupt() — the ranked candidates are surfaced via
    # the __interrupt__ key in the result dict.
    interrupt_payloads = result.get("__interrupt__", [])
    if not interrupt_payloads:
        # This path is only reached if the graph finished without interrupting,
        # which should not happen in the current topology.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Workflow completed without reaching the Human Approval step.",
        )

    # The interrupt value is the list of ranked candidate dicts set by
    # human_approval_node before calling interrupt().
    raw_candidates: list[dict] = interrupt_payloads[0].value
    candidates = [CandidateRankResult(**c) for c in raw_candidates]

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
    Resume the paused workflow, record approved candidates, and send emails.

    Uses ``Command(resume=...)`` to continue execution from the interrupt
    point inside ``human_approval_node``.  The graph then proceeds through
    ``send_interview_emails_node`` before reaching END.  Email outcomes are
    extracted from the final state and returned to the caller.
    """
    config = {"configurable": {"thread_id": body.thread_id}}

    try:
        result = app_graph.invoke(
            Command(resume=body.approved_candidates),
            config=config,
        )
    except Exception as exc:
        logger.exception("Unexpected error while resuming workflow thread_id='%s'", body.thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred while resuming the workflow: {exc}",
        )

    approved: list[str] = result.get("approved_candidates", body.approved_candidates)

    # Extract per-candidate email outcomes from the graph state.
    raw_email_results: list[dict] = result.get("email_results", [])
    email_results: list[EmailResult] = [
        EmailResult(**r) for r in raw_email_results
    ]

    sent_count = sum(1 for r in email_results if r.status in ("sent", "already_sent"))
    failed_count = sum(1 for r in email_results if r.status == "failed")
    workflow_status = "completed_with_errors" if failed_count > 0 else "completed"

    return WorkflowApproveResponse(
        message="Interview invitations processed.",
        thread_id=body.thread_id,
        status=workflow_status,
        approved_candidates=approved,
        sent_count=sent_count,
        failed_count=failed_count,
        email_results=email_results,
    )


# ---------------------------------------------------------------------------
# GET /jobs/{job_id}/workflow/{thread_id}/email-results
# ---------------------------------------------------------------------------

@router.get(
    "/{job_id}/workflow/{thread_id}/email-results",
    response_model=WorkflowEmailResultsResponse,
    summary="Get email invitation delivery results for a workflow thread",
    description=(
        "Retrieves the per-candidate email status, message IDs, and error summaries "
        "for the given workflow thread."
    ),
    tags=["Workflow"],
)
def get_workflow_email_results(
    job_id: str,
    thread_id: str,
) -> WorkflowEmailResultsResponse:
    """
    Retrieve email delivery results for a given job and thread_id.
    """
    config = {"configurable": {"thread_id": thread_id}}

    try:
        state_snapshot = app_graph.get_state(config)
    except Exception as exc:
        logger.exception("Error reading workflow state for thread_id='%s'", thread_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while retrieving workflow state: {exc}",
        )

    if not state_snapshot or not state_snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow thread '{thread_id}' not found.",
        )

    state_values = state_snapshot.values
    thread_job_id = state_values.get("job_id")
    if thread_job_id and thread_job_id != job_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Workflow thread '{thread_id}' belongs to job '{thread_job_id}', not '{job_id}'.",
        )

    raw_email_results = state_values.get("email_results", [])
    email_results = [EmailResult(**r) for r in raw_email_results]

    sent_count = sum(1 for r in email_results if r.status in ("sent", "already_sent"))
    failed_count = sum(1 for r in email_results if r.status == "failed")
    workflow_status = "completed_with_errors" if failed_count > 0 else ("completed" if email_results else "pending")

    return WorkflowEmailResultsResponse(
        job_id=job_id,
        thread_id=thread_id,
        status=workflow_status,
        sent_count=sent_count,
        failed_count=failed_count,
        email_results=email_results,
    )

