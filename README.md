# 🧠 Job Market Intelligence — AI Service

A FastAPI-powered AI microservice that brings intelligent candidate evaluation, semantic resume search, and recruiter-facing Q&A to a job marketplace platform.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Resume Parsing** | Extracts structured data (skills, education, experience) from uploaded PDF resumes using an LLM |
| **Resume Indexing** | Chunks and embeds parsed resumes into a vector store (PostgreSQL) for semantic search |
| **Semantic Retrieval** | Retrieves the most relevant resume chunks for a recruiter's natural-language query via cosine similarity |
| **RAG Q&A** | Answers recruiter questions about a set of candidates using Retrieval-Augmented Generation (Groq LLM) |
| **AI Candidate Ranking** | Scores and ranks all applicants for a job using vector retrieval + LLM evaluation |

---

## 🏗️ Architecture

```
job-market-intelligence/
├── app/
│   ├── main.py                  # FastAPI app + router registration + DB init
│   ├── core/
│   │   └── config.py            # Settings loaded from .env (Pydantic)
│   ├── db/
│   │   ├── base.py              # SQLAlchemy declarative base
│   │   └── session.py           # DB engine + session factory
│   ├── models/                  # SQLAlchemy ORM models
│   │   ├── employee_profile.py
│   │   ├── resume.py
│   │   ├── resume_chunk.py      # Vector-indexed resume segments
│   │   ├── candidate_skill.py
│   │   ├── education.py
│   │   ├── experience.py
│   │   ├── job.py               # JobPost (mirrors Prisma schema)
│   │   └── job_application.py
│   ├── schemas/                 # Pydantic request/response models
│   │   ├── resume.py
│   │   ├── retrieval.py
│   │   ├── rag.py
│   │   └── ranking.py
│   ├── api/                     # FastAPI route handlers
│   │   ├── resume.py            # POST /api/parse-resume
│   │   ├── retrieval.py         # POST /api/retrieve
│   │   ├── rag.py               # POST /rag/query
│   │   └── ranking.py           # POST /jobs/{job_id}/rank-candidates
│   └── services/                # Business logic & integrations
│       ├── pdf_extraction_service.py
│       ├── resume_parser.py
│       ├── resume_repository.py
│       ├── resume_indexing_service.py
│       ├── chunking_service.py
│       ├── embedding_service.py       # OpenRouter embeddings
│       ├── llm_service.py             # Groq LLM calls
│       ├── retrieval_service.py       # Vector similarity search
│       ├── recruiter_rag_service.py   # Full RAG pipeline
│       ├── candidate_evaluation_service.py
│       ├── candidate_ranking_service.py
│       ├── ranking_repository.py
│       ├── resume_embedding_repository.py
│       └── skill_normalizing_service.py
└── requirements.txt
```

---

## 🔌 API Endpoints

### Resume

#### `POST /api/parse-resume`
Upload a candidate's PDF resume to parse and index it.

- **Form Data:** `file` (PDF), `candidate_id` (UUID string)
- **Returns:** Structured resume data (skills, education, experience)
- **Note:** Resume embedding/indexing runs as a background task after parsing.

---

### Retrieval

#### `POST /api/retrieve`
Perform pure semantic vector search over indexed resumes — no LLM involved.

**Request:**
```json
{
  "query": "5 years of Python and machine learning experience",
  "candidate_ids": ["uuid-1", "uuid-2"],
  "k": 5
}
```

**Response:**
```json
{
  "query": "...",
  "total": 5,
  "chunks": [
    { "content": "...", "metadata": { "candidate_id": "...", "section": "..." } }
  ]
}
```

---

### RAG

#### `POST /rag/query`
Ask a natural-language question about a set of candidates. Combines retrieval + Groq LLM generation.

**Request:**
```json
{
  "question": "Which candidates have experience with React and Node.js?",
  "candidate_ids": ["uuid-1", "uuid-2"],
  "k": 5
}
```

**Response:**
```json
{
  "answer": "Candidate A has 3 years of React experience...",
  "sources": [
    { "candidate_id": "uuid-1", "section": "experience" }
  ]
}
```

---

### Ranking

#### `POST /jobs/{job_id}/rank-candidates`
Runs the full AI ranking pipeline for all applicants of a job.

For each applicant:
1. Retrieves top-5 most relevant resume chunks via vector search
2. Sends resume context + job description to the LLM for evaluation
3. Returns a scored, sorted list of candidates

**Response:**
```json
[
  {
    "candidate_id": "uuid-1",
    "candidate_name": "John Doe",
    "overall_score": 87,
    "technical_score": 90,
    "experience_score": 85,
    "project_score": 80,
    "education_score": 88,
    "strengths": ["Strong Python skills", "Relevant domain experience"],
    "weaknesses": ["Limited cloud infrastructure exposure"],
    "recommendation": "Strongly Recommend",
    "summary": "John is an excellent fit for this role...",
    "error": null
  }
]
```

> Scores range from **0–100**. Recommendations: `Strongly Recommend` / `Recommend` / `Neutral` / `Not Recommended`.

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- PostgreSQL (shared with the main app's Prisma-managed database)
- A [Groq](https://console.groq.com/) API key
- An [OpenRouter](https://openrouter.ai/) API key (for embeddings)

### 1. Clone & Create Virtual Environment

```bash
git clone <repo-url>
cd job-market-intelligence

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```env
# PostgreSQL connection string
DATABASE_URL=postgresql://user:password@localhost:5432/your_db

# Groq (LLM for parsing, evaluation, RAG)
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile

# OpenRouter (embeddings)
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-small
```

### 4. Run the Server

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

---

## 🗃️ Database

This service connects to the **same PostgreSQL database** used by the main Next.js/Prisma application. It does **not** run its own migrations — instead, it reads from tables managed by Prisma (`job_post`, `job_application`, `User`, etc.) and creates its own supplementary tables (`resume`, `resume_chunk`, `candidate_skill`, `education`, `experience`, `employee_profile`) on startup via SQLAlchemy.

> ⚠️ Ensure the Prisma migrations for the main app have been applied before starting this service.

---

## 🧩 Key Design Decisions

- **One LLM call per candidate** during ranking — no batching or agents, keeping costs predictable.
- **Vector search scopes to candidate IDs** — retrieval is always filtered to the relevant applicant pool.
- **Background indexing** — resume embedding runs asynchronously after upload, so the parse endpoint responds immediately.
- **Graceful per-candidate failure** — if a single candidate's evaluation fails during ranking, the error is captured in the result and ranking continues for the rest.
- **Provider-agnostic** — LLM provider (Groq) and embedding provider (OpenRouter) are both swappable via environment variables.

---

## 📦 Tech Stack

| Layer | Technology |
|---|---|
| **Framework** | FastAPI |
| **Database ORM** | SQLAlchemy 2.0 |
| **Database** | PostgreSQL (`psycopg2`) |
| **LLM** | Groq (`llama-3.3-70b-versatile` by default) |
| **Embeddings** | OpenRouter (`text-embedding-3-small` by default) |
| **PDF Parsing** | pypdf |
| **Validation** | Pydantic v2 |
| **Server** | Uvicorn |

---

## 📄 License

This project is part of a private job marketplace platform. All rights reserved.
