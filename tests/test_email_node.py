"""
tests/test_email_node.py
-------------------------
Unit tests for send_interview_emails_node.

GmailService and all database calls are fully mocked.
No real Gmail API calls or database connections are made.

Patching strategy
-----------------
``send_interview_emails_node`` uses deferred imports inside the function body:

    from app.services.gmail_service import GmailService, GmailServiceError
    from app.core.config import settings

Because these are local imports (executed every time the function runs), we
must patch at the SOURCE module so the deferred ``from X import Y`` picks up
the mock:

  patch("app.services.gmail_service.GmailService")   -- class instantiation
  patch("app.core.config.settings")                  -- settings object

Top-level imports in nodes.py are patched at the nodes module:

  patch("app.graph.nodes.SessionLocal")
  patch("app.graph.nodes.RankingRepository")
"""
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_profile(candidate_id: str, name: str, email: str):
    p = MagicMock()
    p.id = candidate_id
    p.name = name
    p.email = email
    return p


def _make_job(title: str = "Software Engineer", company: str = "Acme Corp"):
    j = MagicMock()
    j.title = title
    j.company = company
    return j


def _run_node(state: dict, gmail_mock=None, repo_overrides: dict = None):
    """
    Run send_interview_emails_node with all external dependencies mocked.
    """
    if gmail_mock is None:
        gmail_mock = MagicMock()
        gmail_mock.send_interview_email.return_value = "MSG001"

    overrides = repo_overrides or {}
    default_job = _make_job()
    default_profile = _make_profile("c1", "Alice", "alice@example.com")

    mock_settings = MagicMock()
    mock_settings.INTERVIEW_SCHEDULING_URL = "https://calendly.com/test"
    mock_settings.COMPANY_NAME = "Default Co"

    with patch("app.services.gmail_service.GmailService", return_value=gmail_mock), \
         patch("app.core.config.settings", mock_settings), \
         patch("app.graph.nodes.SessionLocal") as mock_sl, \
         patch("app.graph.nodes.RankingRepository") as mock_repo:

        mock_sl.return_value = MagicMock()
        mock_repo.get_job_by_id.return_value = overrides.get("job", default_job)
        mock_repo.get_candidate_profile.return_value = overrides.get("profile", default_profile)
        mock_repo.check_already_invited.return_value = overrides.get("already_invited", (False, None))
        mock_repo.mark_interview_invited.return_value = None
        mock_repo.record_invitation.return_value = MagicMock()

        from app.graph.nodes import send_interview_emails_node
        return send_interview_emails_node(state)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestSendInterviewEmailsNode:

    def test_returns_email_results_key(self):
        """Node always returns a dict with email_results."""
        result = _run_node({"job_id": "job1", "approved_candidates": ["c1"]})
        assert "email_results" in result

    def test_sent_status_and_candidate_name_for_successful_candidate(self):
        """A candidate with valid email and no prior invitation gets status=sent and candidate_name."""
        result = _run_node({"job_id": "job1", "approved_candidates": ["c1"]})
        item = result["email_results"][0]
        assert item["status"] == "sent"
        assert item["candidate_name"] == "Alice"
        assert item["email"] == "alice@example.com"
        assert item["error"] is None

    def test_message_id_stored_on_success(self):
        """Successful send stores the Gmail message ID."""
        gmail = MagicMock()
        gmail.send_interview_email.return_value = "GMAIL_XYZ"
        result = _run_node(
            {"job_id": "job1", "approved_candidates": ["c1"]},
            gmail_mock=gmail,
        )
        assert result["email_results"][0]["message_id"] == "GMAIL_XYZ"

    def test_emails_sent_only_to_approved_candidates(self):
        """Only approved candidates receive emails; count matches exactly."""
        gmail = MagicMock()
        gmail.send_interview_email.return_value = "ID1"

        profiles = {
            "c1": _make_profile("c1", "Alice", "alice@x.com"),
            "c2": _make_profile("c2", "Bob", "bob@x.com"),
            "c3": _make_profile("c3", "Carol", "carol@x.com"),
        }

        mock_settings = MagicMock()
        mock_settings.INTERVIEW_SCHEDULING_URL = "https://cal.test"
        mock_settings.COMPANY_NAME = "Co"

        with patch("app.services.gmail_service.GmailService", return_value=gmail), \
             patch("app.core.config.settings", mock_settings), \
             patch("app.graph.nodes.SessionLocal") as mock_sl, \
             patch("app.graph.nodes.RankingRepository") as mock_repo:

            mock_sl.return_value = MagicMock()
            mock_repo.get_job_by_id.return_value = _make_job()
            mock_repo.get_candidate_profile.side_effect = lambda db, cid: profiles[cid]
            mock_repo.check_already_invited.return_value = (False, None)
            mock_repo.mark_interview_invited.return_value = None
            mock_repo.record_invitation.return_value = MagicMock()

            from app.graph.nodes import send_interview_emails_node
            result = send_interview_emails_node({
                "job_id": "job1",
                "approved_candidates": ["c1", "c2", "c3"],
            })

        assert len(result["email_results"]) == 3
        assert gmail.send_interview_email.call_count == 3

    def test_one_failure_does_not_stop_others(self):
        """If one candidate fails, the rest still get sent."""
        from app.services.gmail_service import GmailSendError

        profiles = {
            "cA": _make_profile("cA", "Alice", "alice@x.com"),
            "cB": _make_profile("cB", "Bob", "bob@x.com"),
            "cC": _make_profile("cC", "Carol", "carol@x.com"),
        }
        call_count = [0]

        def send_side_effect(**kwargs):
            call_count[0] += 1
            if kwargs["candidate_email"] == "bob@x.com":
                raise GmailSendError("Simulated Bob failure")
            return f"MSG_{call_count[0]}"

        gmail = MagicMock()
        gmail.send_interview_email.side_effect = send_side_effect

        mock_settings = MagicMock()
        mock_settings.INTERVIEW_SCHEDULING_URL = "https://cal.test"
        mock_settings.COMPANY_NAME = "Co"

        with patch("app.services.gmail_service.GmailService", return_value=gmail), \
             patch("app.core.config.settings", mock_settings), \
             patch("app.graph.nodes.SessionLocal") as mock_sl, \
             patch("app.graph.nodes.RankingRepository") as mock_repo:

            mock_sl.return_value = MagicMock()
            mock_repo.get_job_by_id.return_value = _make_job()
            mock_repo.get_candidate_profile.side_effect = lambda db, cid: profiles[cid]
            mock_repo.check_already_invited.return_value = (False, None)
            mock_repo.mark_interview_invited.return_value = None
            mock_repo.record_invitation.return_value = MagicMock()

            from app.graph.nodes import send_interview_emails_node
            result = send_interview_emails_node({
                "job_id": "job1",
                "approved_candidates": ["cA", "cB", "cC"],
            })

        statuses = {r["candidate_id"]: r["status"] for r in result["email_results"]}
        assert statuses["cA"] == "sent"
        assert statuses["cB"] == "failed"
        assert statuses["cC"] == "sent"
        assert len(result["email_results"]) == 3

    def test_rejected_candidates_receive_no_email(self):
        """Candidates NOT in approved_candidates must not receive an email."""
        gmail = MagicMock()
        gmail.send_interview_email.return_value = "MSG1"

        result = _run_node(
            {"job_id": "job1", "approved_candidates": ["c1"]},
            gmail_mock=gmail,
        )

        assert gmail.send_interview_email.call_count == 1
        assert len(result["email_results"]) == 1
        assert result["email_results"][0]["candidate_id"] == "c1"

    def test_no_approved_candidates_sends_no_emails(self):
        """Empty approved list -> empty email_results, no GmailService call."""
        gmail = MagicMock()
        result = _run_node(
            {"job_id": "job1", "approved_candidates": []},
            gmail_mock=gmail,
        )
        assert result["email_results"] == []
        gmail.send_interview_email.assert_not_called()

    def test_missing_profile_recorded_as_failed(self):
        """Candidate with no profile record is recorded as failed."""
        result = _run_node(
            {"job_id": "job1", "approved_candidates": ["c1"]},
            repo_overrides={"profile": None},
        )
        assert result["email_results"][0]["status"] == "failed"
        assert "not found" in result["email_results"][0]["error"]

    def test_missing_email_recorded_as_failed(self):
        """Candidate with empty email address is recorded as failed."""
        profile_no_email = _make_profile("c1", "Alice", "")
        result = _run_node(
            {"job_id": "job1", "approved_candidates": ["c1"]},
            repo_overrides={"profile": profile_no_email},
        )
        assert result["email_results"][0]["status"] == "failed"
        assert "email address" in result["email_results"][0]["error"]

    def test_already_invited_candidate_recorded_as_already_sent(self):
        """Candidate already invited gets status=already_sent and no new email is sent."""
        gmail = MagicMock()
        result = _run_node(
            {"job_id": "job1", "approved_candidates": ["c1"]},
            gmail_mock=gmail,
            repo_overrides={"already_invited": (True, "PREV_MSG_123")},
        )
        assert result["email_results"][0]["status"] == "already_sent"
        assert result["email_results"][0]["message_id"] == "PREV_MSG_123"
        gmail.send_interview_email.assert_not_called()

    def test_job_not_found_all_candidates_failed(self):
        """If the job record is missing, all candidates are recorded as failed."""
        result = _run_node(
            {"job_id": "bad_job", "approved_candidates": ["c1", "c2"]},
            repo_overrides={"job": None},
        )
        assert len(result["email_results"]) == 2
        for r in result["email_results"]:
            assert r["status"] == "failed"
            assert "not found" in r["error"]

    def test_email_results_all_recorded_in_state(self):
        """State contains exactly one result dict per approved candidate."""
        gmail = MagicMock()
        gmail.send_interview_email.return_value = "MSG1"

        approved = ["cA", "cB", "cC"]
        profiles = {cid: _make_profile(cid, f"Name_{cid}", f"{cid}@x.com") for cid in approved}

        mock_settings = MagicMock()
        mock_settings.INTERVIEW_SCHEDULING_URL = "https://cal.test"
        mock_settings.COMPANY_NAME = "Co"

        with patch("app.services.gmail_service.GmailService", return_value=gmail), \
             patch("app.core.config.settings", mock_settings), \
             patch("app.graph.nodes.SessionLocal") as mock_sl, \
             patch("app.graph.nodes.RankingRepository") as mock_repo:

            mock_sl.return_value = MagicMock()
            mock_repo.get_job_by_id.return_value = _make_job()
            mock_repo.get_candidate_profile.side_effect = lambda db, cid: profiles[cid]
            mock_repo.check_already_invited.return_value = (False, None)
            mock_repo.mark_interview_invited.return_value = None
            mock_repo.record_invitation.return_value = MagicMock()

            from app.graph.nodes import send_interview_emails_node
            result = send_interview_emails_node({
                "job_id": "job1",
                "approved_candidates": approved,
            })

        assert len(result["email_results"]) == len(approved)
        result_ids = {r["candidate_id"] for r in result["email_results"]}
        assert result_ids == set(approved)

