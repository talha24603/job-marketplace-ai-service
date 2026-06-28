# models/resume.py

from sqlalchemy import (
    Column,
    Integer,
    Text,
    Boolean,
    String,
    ForeignKey,
    JSON
)

from app.db.base import Base


class IndexingStatus:
    PENDING = "PENDING"
    INDEXING = "INDEXING"
    INDEXED = "INDEXED"
    FAILED = "FAILED"


class Resume(Base):
    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True)
    candidate_id = Column(
        String(255),
        ForeignKey("EmployeeProfile.id"),
        nullable=False
    )

    raw_text = Column(Text)

    parsed_data = Column(JSON, nullable=True)

    indexing_status = Column(
        String(50),
        default=IndexingStatus.PENDING,
        nullable=False
    )

    is_active = Column(
        Boolean,
        default=True
    )