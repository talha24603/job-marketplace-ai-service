# models/resume_chunk.py

from sqlalchemy import (
    Column,
    Integer,
    Text,
    ForeignKey,
    JSON,
    Index,
)
from pgvector.sqlalchemy import Vector

from app.db.base import Base

# Dimension of text-embedding-3-small (OpenAI / OpenRouter).
# Must match the value in app/db/migration.py.
EMBEDDING_DIM = 1536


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

    # Native pgvector column — stored and searched in Postgres.
    # The HNSW index is created by the startup migration (app/db/migration.py).
    embedding = Column(Vector(EMBEDDING_DIM), nullable=True)

    __table_args__ = (
        # HNSW index for fast approximate nearest-neighbour cosine search.
        # `m`               — max connections per layer (higher = better recall,
        #                     more memory & build time); 16 is a solid default.
        # `ef_construction` — search width during index build; 64 is standard.
        Index(
            "ix_resume_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
