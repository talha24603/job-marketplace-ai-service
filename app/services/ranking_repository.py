"""
ranking_repository.py
----------------------
Data-access layer for the candidate ranking pipeline.

Responsibilities:
  - Fetch a JobPost by ID.
  - Fetch all candidate IDs who applied for a given job.
  - Fetch a candidate's EmployeeProfile (for display name).
  - Fetch a candidate's JobApplication (for duplicate-send protection).
  - Mark a candidate's application as INTERVIEW_INVITED.

This module contains NO business logic — it only issues database queries.

Future extension points:
  - Add get_cached_evaluation(db, job_id, candidate_id) when caching is added.
  - Add save_evaluation(db, ...) to persist ranking results.
"""
import datetime
import logging

from sqlalchemy.orm import Session

from app.models.employee_profile import EmployeeProfile
from app.models.interview_invitation import InterviewInvitation
from app.models.job import JobPost
from app.models.job_application import JobApplication

logger = logging.getLogger(__name__)

# Status written to JobApplication.status after a successful invitation email.
# Checked before each send to prevent duplicate emails on workflow retry.
INTERVIEW_INVITED_STATUS = "INTERVIEW_INVITED"


class RankingRepository:

    @staticmethod
    def get_job_by_id(db: Session, job_id: str) -> JobPost | None:
        """Return the JobPost row for the given job_id, or None if not found."""
        return db.query(JobPost).filter(JobPost.id == job_id).first()

    @staticmethod
    def get_applicant_ids(db: Session, job_id: str) -> list[str]:
        """
        Return the list of EmployeeProfile IDs who applied for the given job.
        Uses the Prisma-aligned column name `jobPostId` and `employeeProfileId`.
        Returns an empty list if no applications exist.
        """
        rows = (
            db.query(JobApplication.employeeProfileId)
            .filter(JobApplication.jobPostId == job_id)
            .all()
        )
        return [row.employeeProfileId for row in rows]

    @staticmethod
    def get_candidate_profile(db: Session, candidate_id: str) -> EmployeeProfile | None:
        """Return the EmployeeProfile for the given candidate_id, or None."""
        return (
            db.query(EmployeeProfile)
            .filter(EmployeeProfile.id == candidate_id)
            .first()
        )

    @staticmethod
    def get_application(
        db: Session, candidate_id: str, job_id: str
    ) -> JobApplication | None:
        """
        Return the JobApplication linking a candidate to a job, or None.

        Used by the email node to check whether an invitation was already
        sent (via status field) before attempting another send.
        """
        return (
            db.query(JobApplication)
            .filter(
                JobApplication.employeeProfileId == candidate_id,
                JobApplication.jobPostId == job_id,
            )
            .first()
        )

    @staticmethod
    def mark_interview_invited(
        db: Session, candidate_id: str, job_id: str
    ) -> None:
        """
        Set JobApplication.status = INTERVIEW_INVITED for the given
        candidate + job pair and commit immediately.

        Committing per-candidate means the guard is in place even if a
        later candidate in the same batch fails, preventing duplicate
        emails on workflow retry.

        Does nothing (silently) if no matching application row is found.
        """
        updated = (
            db.query(JobApplication)
            .filter(
                JobApplication.employeeProfileId == candidate_id,
                JobApplication.jobPostId == job_id,
            )
            .update({"status": INTERVIEW_INVITED_STATUS})
        )
        db.commit()
        if updated:
            logger.debug(
                "RankingRepository: marked candidate_id='%s' job_id='%s' as %s.",
                candidate_id,
                job_id,
                INTERVIEW_INVITED_STATUS,
            )

    @staticmethod
    def get_invitation(
        db: Session, job_id: str, candidate_id: str
    ) -> InterviewInvitation | None:
        """
        Return the InterviewInvitation record for the given job and candidate, or None.
        """
        return (
            db.query(InterviewInvitation)
            .filter(
                InterviewInvitation.job_id == job_id,
                InterviewInvitation.candidate_id == candidate_id,
            )
            .first()
        )

    @staticmethod
    def get_invitations_by_job(
        db: Session, job_id: str
    ) -> list[InterviewInvitation]:
        """
        Return all InterviewInvitation records associated with a given job_id.
        """
        return (
            db.query(InterviewInvitation)
            .filter(InterviewInvitation.job_id == job_id)
            .order_by(InterviewInvitation.created_at.asc())
            .all()
        )

    @staticmethod
    def record_invitation(
        db: Session,
        job_id: str,
        candidate_id: str,
        email: str,
        status: str,
        gmail_message_id: str | None = None,
        error: str | None = None,
        sent_at: datetime.datetime | None = None,
    ) -> InterviewInvitation:
        """
        Upsert an InterviewInvitation record for a candidate and job.
        Commits immediately per-candidate.
        """
        invitation = (
            db.query(InterviewInvitation)
            .filter(
                InterviewInvitation.job_id == job_id,
                InterviewInvitation.candidate_id == candidate_id,
            )
            .first()
        )

        if invitation is None:
            invitation = InterviewInvitation(
                job_id=job_id,
                candidate_id=candidate_id,
                email=email,
                status=status,
                gmail_message_id=gmail_message_id,
                error=error,
                sent_at=sent_at,
            )
            db.add(invitation)
        else:
            invitation.email = email or invitation.email
            invitation.status = status
            if gmail_message_id is not None:
                invitation.gmail_message_id = gmail_message_id
            if error is not None:
                invitation.error = error
            if sent_at is not None:
                invitation.sent_at = sent_at

        db.commit()
        db.refresh(invitation)
        return invitation

    @staticmethod
    def check_already_invited(
        db: Session, candidate_id: str, job_id: str
    ) -> tuple[bool, str | None]:
        """
        Check if an invitation has already been successfully sent to this candidate for this job.

        Only trusts an InterviewInvitation row with status='sent' AND a non-null
        gmail_message_id as proof of delivery. Anything else (pending, failed,
        or a stale JobApplication status) is treated as not-yet-sent so the
        workflow retries cleanly.

        Returns:
            (is_already_sent, message_id)
        """
        invitation = (
            db.query(InterviewInvitation)
            .filter(
                InterviewInvitation.job_id == job_id,
                InterviewInvitation.candidate_id == candidate_id,
            )
            .first()
        )
        if invitation and invitation.status == "sent" and invitation.gmail_message_id:
            return True, invitation.gmail_message_id

        return False, None
