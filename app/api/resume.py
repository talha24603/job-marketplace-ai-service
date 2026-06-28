from typing import Optional
from fastapi import APIRouter, BackgroundTasks, UploadFile, File, Depends, Form, Query, HTTPException, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.resume_parser import ResumeParserService
from app.services.pdf_extraction_service import PDFExtractionService
from app.services.resume_repository import ResumeRepository
from app.services.resume_indexing_service import ResumeIndexingService

router = APIRouter()


@router.post("/parse-resume")
async def parse_resume(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    candidate_id: Optional[str] = Query(default=None),
    candidate_id_form: Optional[str] = Form(default=None, alias="candidate_id"),
    db: Session = Depends(get_db)
):
    # Resolve candidate_id from query parameter or form body
    resolved_candidate_id = candidate_id or candidate_id_form

    if not resolved_candidate_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=[
                {
                    "loc": ["body", "candidate_id"],
                    "msg": "candidate_id must be provided either as a query parameter or a form field",
                    "type": "value_error"
                }
            ]
        )

    pdf_bytes = await file.read()

    resume_text = PDFExtractionService.extract_text(pdf_bytes)

    parsed_resume = ResumeParserService.parse_resume(resume_text)

    resume = ResumeRepository.save_resume(
        db=db,
        candidate_id=resolved_candidate_id,
        parsed_resume=parsed_resume,
        raw_text=resume_text
    )

    background_tasks.add_task(ResumeIndexingService.index_resume, resume.id)

    return parsed_resume