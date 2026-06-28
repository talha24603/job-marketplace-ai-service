# models/resume_chunk.py

from sqlalchemy import (
    Column,
    Integer,
    Text,
    ForeignKey,
    JSON
)

from app.db.base import Base


class ResumeChunk(Base):
    __tablename__ = "resume_chunks"

    id = Column(Integer, primary_key=True)

    resume_id = Column(
        Integer,
        ForeignKey("resumes.id", ondelete="CASCADE"),
        nullable=False
    )

    content = Column(Text, nullable=False)

    meta_data = Column(JSON, nullable=True)

    # Float vector from the embedding model, stored as a JSON array
    embedding = Column(JSON, nullable=True)
