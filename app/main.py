from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.session import engine
from app.db.base import Base
from app.api.resume import router as resume_router
from app.api.retrieval import router as retrieval_router
from app.api.rag import router as rag_router
from app.api.ranking import router as ranking_router
from app.api.workflow import router as workflow_router

# Import all models to ensure they are registered on Base.metadata before creation
from app.models.employee_profile import EmployeeProfile
from app.models.resume import Resume
from app.models.candidate_skill import CandidateSkill
from app.models.education import Education
from app.models.experience import Experience
from app.models.resume_chunk import ResumeChunk
from app.models.job import JobPost
from app.models.job_application import JobApplication
from app.models.interview_invitation import InterviewInvitation

from app.db.migration import run_migration

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Run pgvector migration before creating tables
    run_migration(engine)
    # Create tables if they do not exist
    Base.metadata.create_all(bind=engine)
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    resume_router,
    prefix="/api"
)

app.include_router(
    retrieval_router,
    prefix="/api"
)

app.include_router(
    rag_router,
    prefix="/rag"
)

app.include_router(
    ranking_router,
    prefix="/jobs"
)

app.include_router(
    workflow_router,
    prefix="/jobs"
)