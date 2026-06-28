import logging

from app.db.session import SessionLocal
from app.models.resume import IndexingStatus
from app.schemas.resume import ResumeParsedOutput
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.resume_repository import ResumeRepository

logger = logging.getLogger(__name__)


class ResumeIndexingService:

    @staticmethod
    def index_resume(resume_id: int) -> None:
        """
        Load a saved resume by ID, generate LangChain Document chunks,
        embed each chunk via OpenRouter, and persist both to the database.

        This method is designed to run as a FastAPI BackgroundTask —
        it opens and closes its own DB session independently of the request.
        """
        db = SessionLocal()

        try:
            resume = ResumeRepository.get_resume_by_id(db, resume_id)

            if not resume:
                logger.error(
                    f"ResumeIndexingService: resume {resume_id} not found."
                )
                return

            if not resume.parsed_data:
                logger.error(
                    f"ResumeIndexingService: resume {resume_id} has no parsed_data."
                )
                ResumeRepository.update_resume_status(
                    db, resume_id, IndexingStatus.FAILED
                )
                return

            # Mark as indexing
            ResumeRepository.update_resume_status(
                db, resume_id, IndexingStatus.INDEXING
            )

            # Reconstruct the parsed output from the stored JSON
            parsed_resume = ResumeParsedOutput.model_validate(
                resume.parsed_data
            )

            # Generate text chunks
            chunking_service = ChunkingService()
            chunks = chunking_service.chunk_resume(parsed_resume)

            # Embed all chunks in a single batched API call
            embeddings = None
            if chunks:
                try:
                    texts = [chunk.page_content for chunk in chunks]
                    embeddings = EmbeddingService.embed_texts(texts)
                    logger.info(
                        f"ResumeIndexingService: generated {len(embeddings)} "
                        f"embedding(s) for resume {resume_id}."
                    )
                except Exception:
                    logger.exception(
                        f"ResumeIndexingService: embedding failed for resume "
                        f"{resume_id}. Chunks will be saved without vectors."
                    )

            # Persist chunks (with embeddings when available)
            ResumeRepository.save_resume_chunks(db, resume_id, chunks, embeddings)

            logger.info(
                f"ResumeIndexingService: resume {resume_id} → "
                f"{len(chunks)} chunk(s) stored "
                f"({'with' if embeddings else 'without'} embeddings)."
            )

            # Mark as indexed
            ResumeRepository.update_resume_status(
                db, resume_id, IndexingStatus.INDEXED
            )

        except Exception:
            logger.exception(
                f"ResumeIndexingService: indexing failed for resume {resume_id}."
            )
            try:
                ResumeRepository.update_resume_status(
                    db, resume_id, IndexingStatus.FAILED
                )
            except Exception:
                logger.exception(
                    f"ResumeIndexingService: could not update status to FAILED "
                    f"for resume {resume_id}."
                )

        finally:
            db.close()
