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
"""
from __future__ import annotations

from typing import Optional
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
    instance so the data survives SQLite serialisation.
    """

    approved_candidates: list[str]
    """
    Candidate IDs approved by HR.  Set only after ``human_approval_node``
    is resumed via ``Command(resume=...)``.
    """
