"""
graph/state.py
--------------
TypedDict state definition for the candidate ranking LangGraph workflow.

Fields
------
job_id              : Primary key of the job being processed.
ranked_candidates   : Ordered list of candidate evaluation results produced by
                      the ranking node.  Each element is a dict serialised from
                      CandidateRankResult so the state remains JSON-serialisable
                      for the SQLite checkpointer.
approved_candidates : Candidate IDs selected by HR during the Human Approval
                      step.  Populated only after the workflow is resumed.
email_results       : Per-candidate email-send outcomes recorded by the
                      send_interview_emails_node.  Each element is a dict with
                      at minimum ``candidate_id``, ``candidate_name``, ``email``, and ``status``
                      (``"sent"``, ``"failed"``, or ``"already_sent"``).
"""
from __future__ import annotations

from typing_extensions import TypedDict


class RankingState(TypedDict, total=False):
    """
    Shared state threaded through every node in the ranking workflow.

    All fields are optional (``total=False``) so individual nodes can return
    only the keys they are responsible for updating.
    """

    job_id: str
    """Primary key of the job whose applicants are being ranked."""

    ranked_candidates: list[dict]
    """
    Sorted list of candidate evaluation results (highest overall_score first).
    Each dict is the ``model_dump()`` of a ``CandidateRankResult`` Pydantic
    instance so the data survives serialization.
    """

    approved_candidates: list[str]
    """
    Candidate IDs approved by HR.  Set only after ``human_approval_node``
    is resumed via ``Command(resume=...)``.
    """

    email_results: list[dict]
    """
    Per-candidate email-send outcomes from ``send_interview_emails_node``.

    Each dict contains:
    - ``candidate_id``   (str)        – EmployeeProfile.id
    - ``candidate_name`` (str | None) – Display name of candidate
    - ``email``          (str)        – Recipient address
    - ``status``         (str)        – ``"sent"`` | ``"failed"`` | ``"already_sent"``
    - ``message_id``     (str | None) – Gmail message ID (when status=="sent" or "already_sent")
    - ``error``          (str | None) – Human-readable reason (when status=="failed")

    All dicts are JSON-serialisable so the checkpointer can persist them.
    """

