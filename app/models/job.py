# models/job_post.py
# Mirrors the Prisma JobPost model (@@map("job_post")).

from sqlalchemy import Column, String, Text, ForeignKey, DateTime
from sqlalchemy.sql import func

from app.db.base import Base


class JobPost(Base):
    """
    Mirrors the Prisma JobPost model.

    Table: job_post
    Primary key: UUID string (matches Prisma @id @default(uuid()))

    The `details` column holds the full job description text — used as
    the query sent to RetrievalService and as context for the LLM.
    """

    __tablename__ = "job_post"

    id = Column(String(255), primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    details = Column(Text, nullable=False)          # job description
    location = Column(String(255), nullable=False)
    salary = Column(String(255), nullable=False)
    company = Column(String(255), nullable=False)
    jobType = Column(String(100), nullable=False)
    category = Column(String(100), nullable=False)
    experience = Column(String(100), nullable=False)
    userId = Column(
        String(255),
        ForeignKey("User.id", ondelete="CASCADE"),
        nullable=False,
    )
    createdAt = Column(DateTime, server_default=func.now(), nullable=False)
