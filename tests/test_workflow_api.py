"""
tests/test_workflow_api.py
--------------------------
Unit tests for the workflow API endpoints:
- POST /jobs/{job_id}/workflow/approve
- GET /jobs/{job_id}/workflow/{thread_id}/email-results
"""
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
import pytest

from app.main import app

client = TestClient(app)


class TestWorkflowApproveAPI:

    @patch("app.api.workflow.app_graph")
    def test_approve_all_successful(self, mock_graph):
        """When all approved candidate emails succeed, status is 'completed'."""
        mock_graph.invoke.return_value = {
            "approved_candidates": ["c1", "c2"],
            "email_results": [
                {
                    "candidate_id": "c1",
                    "candidate_name": "Alice",
                    "email": "alice@example.com",
                    "status": "sent",
                    "message_id": "GMAIL_1",
                    "error": None,
                },
                {
                    "candidate_id": "c2",
                    "candidate_name": "Bob",
                    "email": "bob@example.com",
                    "status": "sent",
                    "message_id": "GMAIL_2",
                    "error": None,
                },
            ],
        }

        response = client.post(
            "/jobs/job123/workflow/approve",
            json={"thread_id": "thread-1", "approved_candidates": ["c1", "c2"]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["sent_count"] == 2
        assert data["failed_count"] == 0
        assert len(data["email_results"]) == 2
        assert data["email_results"][0]["candidate_name"] == "Alice"
        assert data["email_results"][0]["status"] == "sent"
        assert data["email_results"][0]["message_id"] == "GMAIL_1"

    @patch("app.api.workflow.app_graph")
    def test_approve_partial_failure(self, mock_graph):
        """When one candidate email fails, status is 'completed_with_errors'."""
        mock_graph.invoke.return_value = {
            "approved_candidates": ["c1", "c2"],
            "email_results": [
                {
                    "candidate_id": "c1",
                    "candidate_name": "Alice",
                    "email": "alice@example.com",
                    "status": "sent",
                    "message_id": "GMAIL_1",
                    "error": None,
                },
                {
                    "candidate_id": "c2",
                    "candidate_name": "Bob",
                    "email": "bob@invalid",
                    "status": "failed",
                    "message_id": None,
                    "error": "GmailSendError: Invalid recipient",
                },
            ],
        }

        response = client.post(
            "/jobs/job123/workflow/approve",
            json={"thread_id": "thread-1", "approved_candidates": ["c1", "c2"]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed_with_errors"
        assert data["sent_count"] == 1
        assert data["failed_count"] == 1
        assert len(data["email_results"]) == 2
        assert data["email_results"][1]["status"] == "failed"
        assert data["email_results"][1]["error"] == "GmailSendError: Invalid recipient"

    @patch("app.api.workflow.app_graph")
    def test_no_sensitive_tokens_in_response(self, mock_graph):
        """Ensure no secrets or tokens appear in API response."""
        mock_graph.invoke.return_value = {
            "approved_candidates": ["c1"],
            "email_results": [
                {
                    "candidate_id": "c1",
                    "candidate_name": "Alice",
                    "email": "alice@example.com",
                    "status": "sent",
                    "message_id": "GMAIL_SECURE_1",
                    "error": None,
                }
            ],
        }

        response = client.post(
            "/jobs/job123/workflow/approve",
            json={"thread_id": "thread-1", "approved_candidates": ["c1"]},
        )
        content_str = response.text.lower()
        assert "refresh_token" not in content_str
        assert "client_secret" not in content_str
        assert "access_token" not in content_str


class TestWorkflowEmailResultsEndpoint:

    @patch("app.api.workflow.app_graph")
    def test_get_email_results_success(self, mock_graph):
        """Retrieve results for an existing thread."""
        mock_state = MagicMock()
        mock_state.values = {
            "job_id": "job123",
            "email_results": [
                {
                    "candidate_id": "c1",
                    "candidate_name": "Alice",
                    "email": "alice@example.com",
                    "status": "sent",
                    "message_id": "GMAIL_1",
                    "error": None,
                },
                {
                    "candidate_id": "c2",
                    "candidate_name": "Bob",
                    "email": "bob@example.com",
                    "status": "failed",
                    "message_id": None,
                    "error": "Invalid email",
                },
            ],
        }
        mock_graph.get_state.return_value = mock_state

        response = client.get("/jobs/job123/workflow/thread-1/email-results")
        assert response.status_code == 200
        data = response.json()
        assert data["job_id"] == "job123"
        assert data["thread_id"] == "thread-1"
        assert data["status"] == "completed_with_errors"
        assert data["sent_count"] == 1
        assert data["failed_count"] == 1
        assert len(data["email_results"]) == 2

    @patch("app.api.workflow.app_graph")
    def test_get_email_results_not_found(self, mock_graph):
        """404 when workflow thread is not found."""
        mock_graph.get_state.return_value = None

        response = client.get("/jobs/job123/workflow/nonexistent/email-results")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    @patch("app.api.workflow.app_graph")
    def test_get_email_results_mismatched_job(self, mock_graph):
        """400 when thread belongs to a different job."""
        mock_state = MagicMock()
        mock_state.values = {
            "job_id": "other_job_id",
            "email_results": [],
        }
        mock_graph.get_state.return_value = mock_state

        response = client.get("/jobs/job123/workflow/thread-1/email-results")
        assert response.status_code == 400
        assert "belongs to job 'other_job_id'" in response.json()["detail"]
