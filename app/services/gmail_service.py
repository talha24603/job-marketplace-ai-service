"""
services/gmail_service.py
--------------------------
Thin wrapper around the Google Gmail API for sending interview-invitation
emails using OAuth 2.0.

Architecture
------------
LangGraph node -> GmailService -> Google Gmail API

Authentication
--------------
Uses the OAuth 2.0 "installed application" flow:

1. On first use, the service reads ``credentials.json`` (the OAuth client
   secret file downloaded from Google Cloud Console).
2. A one-time browser authorisation grants the ``gmail.send`` scope.
3. The resulting access/refresh token is written to ``gmail_token.json``
   (path configurable via ``GMAIL_TOKEN_PATH``).
4. On subsequent calls the stored refresh token is used automatically;
   expired access tokens are refreshed without user interaction.

Security
--------
* Credentials and tokens are **never** logged or returned to callers.
* All sensitive paths are read from environment / ``settings``; nothing
  is hardcoded.
* The service requests only the minimum required scope:
  ``https://www.googleapis.com/auth/gmail.send``

Usage
-----
::

    gmail = GmailService()
    message_id = gmail.send_interview_email(
        candidate_name="Jane Doe",
        candidate_email="jane@example.com",
        job_title="Software Engineer",
        company_name="Acme Corp",
        scheduling_url="https://calendly.com/acme/interview",
    )
"""
from __future__ import annotations

import base64
import logging
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)

# Only the send scope - no read, no modify, no full access.
_GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.send"]


def _force_ipv4() -> None:
    """
    Force socket DNS resolution to prefer IPv4 (AF_INET).

    On Windows systems with dual-stack IPv6 enabled, Python's default
    `socket.getaddrinfo` prioritizes IPv6 addresses for Google API endpoints
    which can cause 20+ second connection timeouts (`WinError 10060`).
    """
    import socket
    if getattr(socket, "_ipv4_patched", False):
        return

    orig_getaddrinfo = socket.getaddrinfo

    def _getaddrinfo_ipv4(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _getaddrinfo_ipv4
    socket._ipv4_patched = True


# ---------------------------------------------------------------------------
# Custom exception hierarchy
# ---------------------------------------------------------------------------

class GmailServiceError(Exception):
    """Base class for all GmailService exceptions."""


class GmailAuthError(GmailServiceError):
    """Raised when OAuth credentials cannot be loaded or refreshed."""


class GmailSendError(GmailServiceError):
    """Raised when the Gmail API rejects or fails the send request."""


# ---------------------------------------------------------------------------
# Service class
# ---------------------------------------------------------------------------

class GmailService:
    """
    Sends interview-invitation emails via the Gmail API.

    The service is lazily authenticated: credentials are loaded on the
    first call to ``send_interview_email`` rather than at import time,
    so tests can instantiate the class without triggering OAuth.
    """

    def __init__(self) -> None:
        self._service = None  # Lazy; set on first _get_service() call.

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def send_interview_email(
        self,
        *,
        candidate_name: str,
        candidate_email: str,
        job_title: str,
        company_name: str,
        scheduling_url: str,
    ) -> str:
        """
        Send a personalised interview invitation to a single candidate.

        Args:
            candidate_name:  Full name of the candidate.
            candidate_email: Recipient email address.
            job_title:       Title of the job they applied for.
            company_name:    Name of the hiring company.
            scheduling_url:  URL the candidate uses to book a slot.

        Returns:
            The Gmail message ID of the sent email (string).

        Raises:
            GmailAuthError:  OAuth credentials are missing or invalid.
            GmailSendError:  The Gmail API rejected the request.
        """
        service = self._get_service()

        subject = f"Interview Invitation - {job_title}"
        plain_body, html_body = _build_email_bodies(
            candidate_name=candidate_name,
            job_title=job_title,
            company_name=company_name,
            scheduling_url=scheduling_url,
        )

        raw_message = _encode_message(
            sender=settings.GMAIL_SENDER_EMAIL,
            recipient=candidate_email,
            subject=subject,
            plain_body=plain_body,
            html_body=html_body,
        )

        try:
            sent = (
                service.users()
                .messages()
                .send(userId="me", body={"raw": raw_message})
                .execute()
            )
        except Exception as exc:
            # Do NOT include the full exception chain in the log - it may
            # contain token details from the HTTP response.
            logger.error(
                "GmailService: Gmail API send failed for recipient=%s job='%s': %s",
                candidate_email,
                job_title,
                type(exc).__name__,
            )
            raise GmailSendError(
                f"Failed to send email to {candidate_email}: {type(exc).__name__}"
            ) from exc

        message_id: str = sent.get("id", "")
        logger.info(
            "GmailService: email sent successfully to %s (message_id=%s).",
            candidate_email,
            message_id,
        )
        return message_id

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_service(self):
        """
        Return (and lazily initialise) an authenticated Gmail API service.

        On first call:
        - If ``gmail_token.json`` exists, loads it and refreshes if expired.
        - Otherwise launches the browser-based OAuth consent flow.

        Raises:
            GmailAuthError: If credentials cannot be resolved.
        """
        if self._service is not None:
            return self._service

        _force_ipv4()

        try:
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from google.auth.transport.requests import Request
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise GmailAuthError(
                "Google API client libraries are not installed. "
                "Run: pip install google-api-python-client google-auth-httplib2 "
                "google-auth-oauthlib"
            ) from exc

        token_path = Path(settings.GMAIL_TOKEN_PATH)
        creds_path = Path(settings.GMAIL_CREDENTIALS_PATH)

        creds = None

        # Load saved token (contains access + refresh tokens).
        if token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(
                    str(token_path), _GMAIL_SCOPES
                )
            except Exception as exc:
                logger.warning(
                    "GmailService: token file at '%s' could not be loaded (%s). "
                    "Will re-authorise.",
                    token_path,
                    type(exc).__name__,
                )
                creds = None

        # Refresh expired token or run first-time authorisation.
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                    logger.info("GmailService: access token refreshed successfully.")
                except Exception as exc:
                    logger.warning(
                        "GmailService: token refresh failed (%s). Re-authorising.",
                        type(exc).__name__,
                    )
                    creds = None

            if not creds:
                if not creds_path.exists():
                    raise GmailAuthError(
                        f"Gmail credentials file not found at '{creds_path}'. "
                        "Download credentials.json from Google Cloud Console and set "
                        "GMAIL_CREDENTIALS_PATH in your .env file."
                    )
                try:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        str(creds_path), _GMAIL_SCOPES
                    )
                    # run_local_server opens a browser for the consent flow.
                    # Fixed port so the redirect URI is always
                    # http://localhost:8085/ — register this exact URI
                    # (including trailing slash) in Google Cloud Console under
                    # APIs & Services → Credentials → Authorized redirect URIs.
                    creds = flow.run_local_server(port=8085)
                    logger.info("GmailService: OAuth authorisation completed.")
                except Exception as exc:
                    raise GmailAuthError(
                        f"Gmail OAuth authorisation failed: {type(exc).__name__}"
                    ) from exc

            # Persist the new/refreshed token for next run.
            try:
                token_path.parent.mkdir(parents=True, exist_ok=True)
                token_path.write_text(creds.to_json())
                logger.info(
                    "GmailService: token saved to '%s'.", token_path
                )
            except Exception as exc:
                # Non-fatal - the service still works; it just re-auths next time.
                logger.warning(
                    "GmailService: could not save token to '%s': %s",
                    token_path,
                    type(exc).__name__,
                )

        try:
            self._service = build("gmail", "v1", credentials=creds)
        except Exception as exc:
            raise GmailAuthError(
                f"Failed to build Gmail API service: {type(exc).__name__}"
            ) from exc

        return self._service


# ---------------------------------------------------------------------------
# Module-level helpers (pure functions - easy to unit-test independently)
# ---------------------------------------------------------------------------

def _build_email_bodies(
    *,
    candidate_name: str,
    job_title: str,
    company_name: str,
    scheduling_url: str,
) -> tuple[str, str]:
    """
    Return (plain_text, html) email body pair for an interview invitation.

    Both versions contain identical information; the HTML version adds
    light formatting for clients that render it.
    """
    plain = (
        f"Hello {candidate_name},\n\n"
        f"We are pleased to invite you to an interview for the {job_title} position "
        f"at {company_name}.\n\n"
        f"Please use the following link to select a suitable interview date and time:\n"
        f"{scheduling_url}\n\n"
        f"The available times shown on the scheduling page are based on the "
        f"interviewer's availability.\n\n"
        f"If you have any questions, please do not hesitate to reach out to us.\n\n"
        f"We look forward to speaking with you.\n\n"
        f"Regards,\n"
        f"{company_name} Recruitment Team"
    )

    html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        "  <title>Interview Invitation</title>\n"
        "</head>\n"
        '<body style="font-family: Arial, Helvetica, sans-serif; font-size: 15px;'
        ' color: #222222; max-width: 600px; margin: 0 auto; padding: 24px;">\n\n'
        f"  <p>Hello <strong>{candidate_name}</strong>,</p>\n\n"
        "  <p>\n"
        f"    We are pleased to invite you to an interview for the\n"
        f"    <strong>{job_title}</strong> position at <strong>{company_name}</strong>.\n"
        "  </p>\n\n"
        "  <p>\n"
        "    Please use the link below to select a suitable interview date and time:\n"
        "  </p>\n\n"
        '  <p style="margin: 24px 0;">\n'
        f'    <a href="{scheduling_url}"\n'
        '       style="background-color: #1a73e8; color: #ffffff; padding: 12px 24px;'
        ' text-decoration: none; border-radius: 4px; font-weight: bold;">\n'
        "      Schedule Your Interview\n"
        "    </a>\n"
        "  </p>\n\n"
        "  <p>\n"
        "    The available times shown on the scheduling page are based on the\n"
        "    interviewer's availability.\n"
        "  </p>\n\n"
        "  <p>\n"
        "    If you have any questions, please do not hesitate to reach out to us.\n"
        "    We look forward to speaking with you.\n"
        "  </p>\n\n"
        "  <p>\n"
        "    Regards,<br>\n"
        f"    <strong>{company_name} Recruitment Team</strong>\n"
        "  </p>\n\n"
        "</body>\n"
        "</html>"
    )

    return plain, html


def _encode_message(
    *,
    sender: str,
    recipient: str,
    subject: str,
    plain_body: str,
    html_body: str,
) -> str:
    """
    Build a MIME multipart/alternative message and Base64-encode it for
    the Gmail API ``raw`` field.

    Returns:
        URL-safe Base64-encoded string.
    """
    message = MIMEMultipart("alternative")
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = recipient

    # Plain text first (fallback), HTML second (preferred by clients).
    message.attach(MIMEText(plain_body, "plain", "utf-8"))
    message.attach(MIMEText(html_body, "html", "utf-8"))

    raw_bytes = message.as_bytes()
    return base64.urlsafe_b64encode(raw_bytes).decode("utf-8")
