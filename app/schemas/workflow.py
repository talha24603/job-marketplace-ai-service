"""
schemas/workflow.py
--------------------
Pydantic request and response schemas for the LangGraph ranking workflow
endpoints.

Schemas
-------
WorkflowStartResponse   : Returned by POST /jobs/{job_id}/workflow/start
WorkflowApproveRequest  : Body expected by POST /jobs/{job_id}/workflow/approve
WorkflowApproveResponse : Returned by POST /jobs/{job_id}/workflow/approve
"""
from __future__ import annotations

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


class WorkflowApproveResponse(BaseModel):
    """
    Response from the workflow approve endpoint.

    Confirms that the approval was recorded in the graph state and that the
    workflow has advanced past the Human Approval node.
    """

    message: str = Field(
        default="Candidate approvals recorded successfully.",
    )
    thread_id: str = Field(
        ...,
        description="Workflow thread identifier (echoed back for correlation).",
    )
    status: str = Field(
        default="approved",
        description="Fixed value confirming the approval step is complete.",
    )
    approved_candidates: list[str] = Field(
        ...,
        description="The approved candidate IDs as stored in the graph state.",
    )
