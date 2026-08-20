"""
schemas/workflow.py
--------------------
Pydantic request and response schemas for the LangGraph ranking workflow
endpoints.

Schemas
-------
WorkflowStartResponse   : Returned by POST /jobs/{job_id}/workflow/start
WorkflowApproveRequest  : Body expected by POST /jobs/{job_id}/workflow/approve
EmailResult             : Per-candidate email-send outcome (part of approve response)
WorkflowApproveResponse : Returned by POST /jobs/{job_id}/workflow/approve
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from app.schemas.ranking import CandidateRankResult


class WorkflowStartResponse(BaseModel):
    """
    Response from the workflow start endpoint.

    Returned after the LangGraph graph pauses at the human approval interrupt.
    The frontend should display ``candidates`` to HR and, after approval,
    submit the approved subset to the approve endpoint along with ``thread_id``.
    """

    thread_id: str = Field(
        ...,
        description="Unique identifier for this workflow run. "
                    "Must be supplied to the approve endpoint to resume.",
    )
    status: str = Field(
        default="paused_for_approval",
        description="Fixed value indicating the graph is paused at the "
                    "Human Approval interrupt.",
    )
    candidates: list[CandidateRankResult] = Field(
        ...,
        description="Ranked candidate list returned by the AI ranking pipeline, "
                    "highest overall_score first.",
    )


class WorkflowApproveRequest(BaseModel):
    """
    Request body for the workflow approve endpoint.

    HR supplies the ``thread_id`` received from the start endpoint and the
    list of ``candidate_id`` values they wish to advance.
    """

    thread_id: str = Field(
        ...,
        description="Workflow thread identifier returned by the start endpoint.",
    )
    approved_candidates: list[str] = Field(
        ...,
        description="List of candidate_id strings approved by HR.",
    )


class EmailResult(BaseModel):
    """
    Outcome of a single interview-invitation email send attempt.

    Produced by ``send_interview_emails_node`` for every approved candidate
    and surfaced in ``WorkflowApproveResponse.email_results``.
    """

    candidate_id: str = Field(
        ...,
        description="EmployeeProfile.id of the candidate.",
    )
    email: str = Field(
        default="",
        description="Recipient email address (empty if the profile had none).",
    )
    status: str = Field(
        ...,
        description="'sent' | 'failed' | 'skipped'.",
    )
    message_id: Optional[str] = Field(
        default=None,
        description="Gmail message ID returned by the API on a successful send.",
    )
    error: Optional[str] = Field(
        default=None,
        description="Human-readable error description when status is 'failed' or 'skipped'.",
    )


class WorkflowApproveResponse(BaseModel):
    """
    Response from the workflow approve endpoint.

    Confirms that HR approval was recorded, interview invitation emails were
    processed, and provides per-candidate email outcomes.
    """

    message: str = Field(
        default="Interview invitations processed.",
    )
    thread_id: str = Field(
        ...,
        description="Workflow thread identifier (echoed back for correlation).",
    )
    status: str = Field(
        default="completed",
        description="Fixed value confirming the full post-approval workflow completed.",
    )
    approved_candidates: list[str] = Field(
        ...,
        description="The approved candidate IDs as stored in the graph state.",
    )
    email_results: list[EmailResult] = Field(
        default_factory=list,
        description="Per-candidate email send outcomes from send_interview_emails_node.",
    )

