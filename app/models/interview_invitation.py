# models/interview_invitation.py

import uuid
from sqlalchemy import Column, String, ForeignKey, DateTime, UniqueConstraint, Text
from sqlalchemy.sql import func

from app.db.base import Base


class InterviewInvitation(Base):
    """
    Tracks interview invitation email send attempts and outcomes per job and candidate.
    
    Table: interview_invitation
    """

    __tablename__ = "interview_invitation"

    id = Column(String(255), primary_key=True, index=True, default=lambda: str(uuid.uuid4()))
    
    job_id = Column(
        String(255),
        ForeignKey("job_post.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    
    candidate_id = Column(
        String(255),
        ForeignKey("EmployeeProfile.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    
    email = Column(String(255), nullable=False)
    status = Column(String(50), default="pending", nullable=False)  # pending, sent, failed, already_sent
    gmail_message_id = Column(String(255), nullable=True)
    error = Column(Text, nullable=True)
    sent_at = Column(DateTime, nullable=True)
    
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("job_id", "candidate_id", name="uq_job_candidate_invitation"),
    )
