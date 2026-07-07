# models/job_application.py
# Mirrors the Prisma JobApplication model exactly.

from sqlalchemy import Column, String, ForeignKey, DateTime, UniqueConstraint
from sqlalchemy.sql import func

from app.db.base import Base


class JobApplication(Base):
    """
    Mirrors the Prisma JobApplication model.

    Table: JobApplication  (no @@map in Prisma, so Prisma uses the model name)
    Primary key: UUID string.

    @@unique([employeeProfileId, jobPostId]) is enforced via UniqueConstraint.
    """

    __tablename__ = "JobApplication"

    id = Column(String(255), primary_key=True, index=True)
    appliedAt = Column(DateTime, server_default=func.now(), nullable=False)
    status = Column(String(50), default="PENDING", nullable=False)

    employeeProfileId = Column(
        String(255),
        ForeignKey("EmployeeProfile.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    jobPostId = Column(
        String(255),
        ForeignKey("job_post.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    __table_args__ = (
        UniqueConstraint("employeeProfileId", "jobPostId", name="uq_employee_job"),
    )
