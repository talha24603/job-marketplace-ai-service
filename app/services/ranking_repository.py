"""
ranking_repository.py
----------------------
Data-access layer for the candidate ranking pipeline.

Responsibilities:
  - Fetch a JobPost by ID.
  - Fetch all candidate IDs who applied for a given job.
  - Fetch a candidate's EmployeeProfile (for display name).

This module contains NO business logic — it only issues database queries.

Future extension points:
  - Add get_cached_evaluation(db, job_id, candidate_id) when caching is added.
  - Add save_evaluation(db, ...) to persist ranking results.
"""
import logging

from sqlalchemy.orm import Session

from app.models.employee_profile import EmployeeProfile
from app.models.job import JobPost
from app.models.job_application import JobApplication

logger = logging.getLogger(__name__)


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
