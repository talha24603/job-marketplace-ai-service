"""
tests/test_gmail_service.py
----------------------------
Unit tests for GmailService and its pure-function helpers.

All Google API calls are mocked -- no real Gmail API is invoked.
"""
import base64
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ---------------------------------------------------------------------------
# Tests for _build_email_bodies
# ---------------------------------------------------------------------------

class TestBuildEmailBodies:
    """Pure-function tests - no mocking needed."""

    def _import(self):
        from app.services.gmail_service import _build_email_bodies
        return _build_email_bodies

    def test_plain_contains_candidate_name(self):
        _build_email_bodies = self._import()
        plain, _ = _build_email_bodies(
            candidate_name="Jane Doe",
            job_title="Engineer",
            company_name="Acme",
            scheduling_url="https://cal.example.com",
        )
        assert "Jane Doe" in plain

    def test_plain_contains_job_title(self):
        _build_email_bodies = self._import()
        plain, _ = _build_email_bodies(
            candidate_name="Jane",
            job_title="Backend Developer",
            company_name="Corp",
            scheduling_url="https://cal.example.com",
        )
        assert "Backend Developer" in plain

    def test_plain_contains_scheduling_url(self):
        _build_email_bodies = self._import()
        plain, _ = _build_email_bodies(
            candidate_name="Jane",
            job_title="Engineer",
            company_name="Corp",
            scheduling_url="https://calendly.com/test",
        )
        assert "https://calendly.com/test" in plain

    def test_html_contains_candidate_name(self):
        _build_email_bodies = self._import()
        _, html = _build_email_bodies(
            candidate_name="Bob Smith",
            job_title="Engineer",
            company_name="Acme",
            scheduling_url="https://cal.example.com",
        )
        assert "Bob Smith" in html

    def test_html_contains_scheduling_url_as_href(self):
        _build_email_bodies = self._import()
        _, html = _build_email_bodies(
            candidate_name="Bob",
            job_title="Engineer",
            company_name="Corp",
            scheduling_url="https://calendly.com/link",
        )
        assert "https://calendly.com/link" in html


# ---------------------------------------------------------------------------
# Tests for _encode_message
# ---------------------------------------------------------------------------

class TestEncodeMessage:
    def _import(self):
        from app.services.gmail_service import _encode_message
        return _encode_message

    def test_returns_base64_string(self):
        _encode_message = self._import()
        result = _encode_message(
            sender="from@example.com",
            recipient="to@example.com",
            subject="Test",
            plain_body="Hello",
            html_body="<p>Hello</p>",
        )
        # Must be decodable as url-safe base64
        decoded = base64.urlsafe_b64decode(result + "==")
        assert len(decoded) > 0

    def test_decoded_contains_subject(self):
        _encode_message = self._import()
        result = _encode_message(
            sender="from@example.com",
            recipient="to@example.com",
            subject="My Subject Line",
            plain_body="body",
            html_body="<p>body</p>",
        )
        decoded = base64.urlsafe_b64decode(result + "==").decode("utf-8", errors="replace")
        assert "My Subject Line" in decoded

    def test_decoded_contains_recipient(self):
        _encode_message = self._import()
        result = _encode_message(
            sender="from@example.com",
            recipient="jane@company.com",
            subject="Subject",
            plain_body="body",
            html_body="<p>body</p>",
        )
        decoded = base64.urlsafe_b64decode(result + "==").decode("utf-8", errors="replace")
        assert "jane@company.com" in decoded


# ---------------------------------------------------------------------------
# Tests for GmailService.send_interview_email
# ---------------------------------------------------------------------------

class TestGmailServiceSend:
    """
    Tests for the main send method.
    The Gmail API client is fully mocked -- no network calls are made.
    """

    def _make_service_with_mock_api(self, message_id="MSG123"):
        """
        Return a GmailService instance whose internal _service is pre-set
        to a mock that simulates a successful API call.
        """
        from app.services.gmail_service import GmailService
        svc = GmailService()

        mock_send_result = {"id": message_id}
        mock_messages = MagicMock()
        mock_messages.send.return_value.execute.return_value = mock_send_result

        mock_users = MagicMock()
        mock_users.messages.return_value = mock_messages

        mock_api = MagicMock()
        mock_api.users.return_value = mock_users

        svc._service = mock_api
        return svc, mock_messages

    def test_send_returns_message_id(self):
        svc, _ = self._make_service_with_mock_api(message_id="GMAIL_ID_001")
        with patch("app.services.gmail_service.settings") as mock_settings:
            mock_settings.GMAIL_SENDER_EMAIL = "sender@example.com"
            result = svc.send_interview_email(
                candidate_name="Alice",
                candidate_email="alice@example.com",
                job_title="Software Engineer",
                company_name="Acme",
                scheduling_url="https://calendly.com/acme",
            )
        assert result == "GMAIL_ID_001"

    def test_send_calls_gmail_api_once(self):
        svc, mock_messages = self._make_service_with_mock_api()
        with patch("app.services.gmail_service.settings") as mock_settings:
            mock_settings.GMAIL_SENDER_EMAIL = "sender@example.com"
            svc.send_interview_email(
                candidate_name="Alice",
                candidate_email="alice@example.com",
                job_title="Engineer",
                company_name="Acme",
                scheduling_url="https://calendly.com/acme",
            )
        mock_messages.send.assert_called_once()

    def test_send_raises_gmail_send_error_on_api_failure(self):
        from app.services.gmail_service import GmailService, GmailSendError
        svc = GmailService()

        mock_messages = MagicMock()
        mock_messages.send.return_value.execute.side_effect = Exception("API error")

        mock_users = MagicMock()
        mock_users.messages.return_value = mock_messages

        mock_api = MagicMock()
        mock_api.users.return_value = mock_users
        svc._service = mock_api

        with patch("app.services.gmail_service.settings") as mock_settings:
            mock_settings.GMAIL_SENDER_EMAIL = "sender@example.com"
            with pytest.raises(GmailSendError):
                svc.send_interview_email(
                    candidate_name="Bob",
                    candidate_email="bob@example.com",
                    job_title="Engineer",
                    company_name="Corp",
                    scheduling_url="https://calendly.com/corp",
                )

    def test_missing_credentials_file_raises_gmail_auth_error(self):
        """GmailAuthError raised when credentials.json doesn't exist."""
        from app.services.gmail_service import GmailService, GmailAuthError

        svc = GmailService()
        # _service is None; _get_service will try to load credentials

        with patch("app.services.gmail_service.settings") as mock_settings:
            mock_settings.GMAIL_TOKEN_PATH = "/nonexistent/token.json"
            mock_settings.GMAIL_CREDENTIALS_PATH = "/nonexistent/credentials.json"
            mock_settings.GMAIL_SENDER_EMAIL = "sender@example.com"

            # Patch the google imports to allow the flow to reach the file-check
            with patch.dict("sys.modules", {
                "google.oauth2.credentials": MagicMock(),
                "google_auth_oauthlib.flow": MagicMock(),
                "google.auth.transport.requests": MagicMock(),
                "googleapiclient.discovery": MagicMock(),
            }):
                with pytest.raises(GmailAuthError, match="not found"):
                    svc._get_service()
