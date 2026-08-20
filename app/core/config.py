import os
from dotenv import load_dotenv
from pydantic import BaseModel

# Load environment variables from .env file
load_dotenv()


class Settings(BaseModel):
    DATABASE_URL: str = os.getenv("DATABASE_URL", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_EMBEDDING_MODEL: str = os.getenv(
        "OPENROUTER_EMBEDDING_MODEL",
        "openai/text-embedding-3-small",  # default; any OpenRouter-supported embedding model works
    )

    # ------------------------------------------------------------------
    # Gmail / OAuth 2.0 settings
    # ------------------------------------------------------------------

    # Absolute path to the OAuth 2.0 client-secret file downloaded from
    # Google Cloud Console (APIs & Services → Credentials → OAuth 2.0).
    # Example: /home/user/secrets/credentials.json
    GMAIL_CREDENTIALS_PATH: str = os.getenv("GMAIL_CREDENTIALS_PATH", "credentials.json")

    # Where to persist the OAuth access/refresh token after the first
    # browser-based authorisation.  Keep this file out of source control.
    GMAIL_TOKEN_PATH: str = os.getenv("GMAIL_TOKEN_PATH", "gmail_token.json")

    # The Gmail address that will appear in the "From" field of every
    # outbound interview-invitation email.
    GMAIL_SENDER_EMAIL: str = os.getenv("GMAIL_SENDER_EMAIL", "")

    # ------------------------------------------------------------------
    # Interview invitation content settings
    # ------------------------------------------------------------------

    # Link sent to candidates so they can self-schedule an interview
    # (e.g. a Calendly page).  Replace with the real URL before launch.
    INTERVIEW_SCHEDULING_URL: str = os.getenv(
        "INTERVIEW_SCHEDULING_URL",
        "https://calendly.com/your-company/interview",
    )

    # Fallback company name used in emails when the job record does not
    # contain one (should not happen with valid data, but acts as a guard).
    COMPANY_NAME: str = os.getenv("COMPANY_NAME", "Our Company")


settings = Settings()

