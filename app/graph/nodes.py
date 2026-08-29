"""
graph/nodes.py
--------------
Node functions for the candidate ranking LangGraph workflow.

Nodes
-----
ranking_node              : Calls CandidateRankingService and stores ranked results
                            in the graph state.
human_approval_node       : Pauses the workflow via interrupt(), forwards ranked
                            candidates to the caller, then stores the HR-approved
                            candidate IDs upon resume.
send_interview_emails_node: Sends personalised interview-invitation emails to every
                            HR-approved candidate via GmailService.  Individual
                            failures are recorded without stopping the workflow.
"""
from __future__ import annotations

import logging

from app.db.session import SessionLocal
from app.graph.state import RankingState
from app.services.candidate_ranking_service import CandidateRankingService
from app.services.ranking_repository import RankingRepository, INTERVIEW_INVITED_STATUS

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


# ---------------------------------------------------------------------------
# Send interview emails node
# ---------------------------------------------------------------------------

def send_interview_emails_node(state: RankingState) -> dict:
    """
    Send personalised interview-invitation emails to every HR-approved candidate.

    Reads ``approved_candidates`` (list of EmployeeProfile IDs) from state,
    looks up each candidate's profile and the job record, then calls
    ``GmailService`` for each one.

    Design principles
    -----------------
    * **Per-candidate isolation** — each candidate is wrapped in its own
      try/except so one failure never prevents others from receiving an email.
    * **Duplicate protection** — before sending, the node checks whether
      an invitation was already successfully sent.  If it is, the candidate is
      recorded with ``status="already_sent"`` and skipped.
    * **Minimal DB scope** — one session for the whole node; individual
      invitation updates commit per-candidate so tracking is persistent even if
      the node partially fails.
    * **No credential leakage** — ``GmailService`` errors are caught and
      their type/summary is recorded; raw credentials/tokens are never propagated.

    Args:
        state: Current graph state with at least ``job_id`` and
               ``approved_candidates``.

    Returns:
        Partial state update with ``email_results`` populated.
    """
    import datetime
    # Import here so tests can mock GmailService before this module is used.
    from app.services.gmail_service import GmailService, GmailServiceError
    from app.core.config import settings

    job_id: str = state.get("job_id", "")
    approved_candidates: list[str] = state.get("approved_candidates", [])

    logger.info("==================================================")
    logger.info("[LANGGRAPH NODE: send_interview_emails_node] Starting.")
    logger.info(
        f"[LANGGRAPH NODE: send_interview_emails_node] "
        f"job_id='{job_id}', approved_candidates_count={len(approved_candidates)}"
    )

    email_results: list[dict] = []

    if not approved_candidates:
        logger.info(
            "[LANGGRAPH NODE: send_interview_emails_node] "
            "No approved candidates — skipping email step."
        )
        logger.info("==================================================")
        return {"email_results": email_results}

    db = SessionLocal()
    gmail = GmailService()

    try:
        # ------------------------------------------------------------------ #
        # Fetch the job record (title + company for email content)
        # ------------------------------------------------------------------ #
        job = RankingRepository.get_job_by_id(db, job_id)
        if job is None:
            logger.error(
                "[LANGGRAPH NODE: send_interview_emails_node] "
                "Job not found for job_id='%s'. Cannot send emails.",
                job_id,
            )
            # Record every approved candidate as failed.
            for candidate_id in approved_candidates:
                err_msg = f"Job record not found for job_id='{job_id}'."
                profile = RankingRepository.get_candidate_profile(db, candidate_id)
                cand_name = profile.name if profile and profile.name else candidate_id
                cand_email = (profile.email or "").strip() if profile else ""
                try:
                    RankingRepository.record_invitation(
                        db=db,
                        job_id=job_id,
                        candidate_id=candidate_id,
                        email=cand_email,
                        status="failed",
                        error=err_msg,
                    )
                except Exception as db_exc:
                    logger.warning(
                        "[LANGGRAPH NODE: send_interview_emails_node] "
                        "Could not persist failed invitation record: %s",
                        db_exc,
                    )

                email_results.append({
                    "candidate_id": candidate_id,
                    "candidate_name": cand_name,
                    "email": cand_email,
                    "status": "failed",
                    "message_id": None,
                    "error": err_msg,
                })
            return {"email_results": email_results}

        job_title: str = job.title
        company_name: str = job.company or settings.COMPANY_NAME
        scheduling_url: str = settings.INTERVIEW_SCHEDULING_URL

        logger.info(
            "[LANGGRAPH NODE: send_interview_emails_node] "
            "Job resolved: title='%s', company='%s'.",
            job_title,
            company_name,
        )

        # ------------------------------------------------------------------ #
        # Process each approved candidate individually
        # ------------------------------------------------------------------ #
        print(f"\n{'='*60}")
        print(f"[EMAIL NODE] Processing {len(approved_candidates)} approved candidate(s)")
        print(f"{'='*60}")
        for candidate_id in approved_candidates:
            result: dict = {
                "candidate_id": candidate_id,
                "candidate_name": None,
                "email": "",
                "status": "failed",
                "message_id": None,
                "error": None,
            }

            print(f"\n  → Candidate ID: {candidate_id}")
            try:
                # Step 1: Fetch candidate profile.
                profile = RankingRepository.get_candidate_profile(db, candidate_id)
                if profile is None:
                    logger.warning(
                        "[LANGGRAPH NODE: send_interview_emails_node] "
                        "Profile not found for candidate_id='%s'. Skipping.",
                        candidate_id,
                    )
                    err_msg = "Candidate profile not found in database."
                    result.update({
                        "candidate_name": candidate_id,
                        "email": "",
                        "status": "failed",
                        "error": err_msg,
                    })
                    try:
                        RankingRepository.record_invitation(
                            db=db,
                            job_id=job_id,
                            candidate_id=candidate_id,
                            email="",
                            status="failed",
                            error=err_msg,
                        )
                    except Exception as db_exc:
                        logger.warning("Could not persist failed invitation: %s", db_exc)
                    email_results.append(result)
                    continue

                candidate_name: str = profile.name or candidate_id
                candidate_email: str = (profile.email or "").strip()
                result["candidate_name"] = candidate_name
                result["email"] = candidate_email
                print(f"     Name:  {candidate_name}")
                print(f"     Email: {candidate_email if candidate_email else '(NO EMAIL IN DB - will be skipped)'}")

                if not candidate_email:
                    print(f"     ⚠ SKIP: No email address found in database for this candidate")
                    logger.warning(
                        "[LANGGRAPH NODE: send_interview_emails_node] "
                        "No email address for candidate_id='%s' (name='%s'). Skipping.",
                        candidate_id,
                        candidate_name,
                    )
                    err_msg = "Candidate has no email address on record."
                    result.update({
                        "status": "failed",
                        "error": err_msg,
                    })
                    try:
                        RankingRepository.record_invitation(
                            db=db,
                            job_id=job_id,
                            candidate_id=candidate_id,
                            email="",
                            status="failed",
                            error=err_msg,
                        )
                    except Exception as db_exc:
                        logger.warning("Could not persist failed invitation: %s", db_exc)
                    email_results.append(result)
                    continue

                # Step 2: Duplicate-send protection.
                is_already_sent, existing_msg_id = RankingRepository.check_already_invited(
                    db, candidate_id, job_id
                )
                if is_already_sent:
                    print(f"     ⚠ SKIP: Already invited (message_id={existing_msg_id})")
                    logger.info(
                        "[LANGGRAPH NODE: send_interview_emails_node] "
                        "Candidate '%s' already invited. Skipping duplicate send.",
                        candidate_id,
                    )
                    result.update({
                        "status": "already_sent",
                        "message_id": existing_msg_id,
                        "error": None,
                    })
                    email_results.append(result)
                    continue

                # Step 3: Record pending state & Send email.
                try:
                    RankingRepository.record_invitation(
                        db=db,
                        job_id=job_id,
                        candidate_id=candidate_id,
                        email=candidate_email,
                        status="pending",
                    )
                except Exception as db_exc:
                    logger.warning("Could not mark invitation as pending: %s", db_exc)

                print(f"     ✉ SENDING email to: {candidate_email} ...")
                logger.info(
                    "[LANGGRAPH NODE: send_interview_emails_node] "
                    "Sending invitation to '%s' (%s)...",
                    candidate_name,
                    candidate_email,
                )
                message_id = gmail.send_interview_email(
                    candidate_name=candidate_name,
                    candidate_email=candidate_email,
                    job_title=job_title,
                    company_name=company_name,
                    scheduling_url=scheduling_url,
                )

                # Step 4: Persist successful status — commit per-candidate for safety.
                now = datetime.datetime.now(datetime.timezone.utc)
                try:
                    RankingRepository.record_invitation(
                        db=db,
                        job_id=job_id,
                        candidate_id=candidate_id,
                        email=candidate_email,
                        status="sent",
                        gmail_message_id=message_id,
                        sent_at=now,
                    )
                    RankingRepository.mark_interview_invited(db, candidate_id, job_id)
                except Exception as db_exc:
                    logger.warning("Could not update invitation record to sent: %s", db_exc)

                result.update({
                    "status": "sent",
                    "message_id": message_id,
                    "error": None,
                })
                print(f"     ✅ SUCCESS: Email sent to {candidate_email} (message_id={message_id})")
                logger.info(
                    "[LANGGRAPH NODE: send_interview_emails_node] "
                    "Email sent to '%s' (message_id=%s).",
                    candidate_email,
                    message_id,
                )

            except GmailServiceError as exc:
                error_summary = f"{type(exc).__name__}: {exc}"
                print(f"     ❌ FAILED (GmailServiceError): {error_summary}")
                logger.error(
                    "[LANGGRAPH NODE: send_interview_emails_node] "
                    "GmailServiceError for candidate_id='%s': %s",
                    candidate_id,
                    type(exc).__name__,
                )
                result.update({"status": "failed", "error": error_summary})
                try:
                    RankingRepository.record_invitation(
                        db=db,
                        job_id=job_id,
                        candidate_id=candidate_id,
                        email=result.get("email", ""),
                        status="failed",
                        error=error_summary,
                    )
                except Exception as db_exc:
                    logger.warning("Could not update invitation record to failed: %s", db_exc)

            except Exception as exc:
                error_summary = f"Unexpected error: {type(exc).__name__}: {exc}"
                print(f"     ❌ FAILED (Unexpected): {error_summary}")
                logger.exception(
                    "[LANGGRAPH NODE: send_interview_emails_node] "
                    "Unexpected error for candidate_id='%s': %s",
                    candidate_id,
                    type(exc).__name__,
                )
                result.update({"status": "failed", "error": error_summary})
                try:
                    RankingRepository.record_invitation(
                        db=db,
                        job_id=job_id,
                        candidate_id=candidate_id,
                        email=result.get("email", ""),
                        status="failed",
                        error=error_summary,
                    )
                except Exception as db_exc:
                    logger.warning("Could not update invitation record to failed: %s", db_exc)

            email_results.append(result)

    finally:
        db.close()

    sent_count = sum(1 for r in email_results if r.get("status") in ("sent", "already_sent"))
    failed_count = sum(1 for r in email_results if r.get("status") == "failed")

    print(f"\n{'='*60}")
    print(f"[EMAIL NODE] Done — Sent: {sent_count}, Failed: {failed_count}")
    print(f"{'='*60}\n")
    logger.info(
        "[LANGGRAPH NODE: send_interview_emails_node] Complete. "
        "sent=%d (including already_sent), failed=%d.",
        sent_count,
        failed_count,
    )
    logger.info("==================================================")

    return {"email_results": email_results}

