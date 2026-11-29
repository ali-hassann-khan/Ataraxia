"""Tests for authenticated feed variety requests."""

import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from backend.feedback.api import create_router
from backend.feedback.repository import UnknownSessionError


class FakeVarietyService:
    def __init__(self):
        self.calls = []
        self.result = None

    def create_variety_request(self, user_id, session_id):
        self.calls.append((user_id, session_id))

        if isinstance(self.result, Exception):
            raise self.result

        return self.result


class FakeResult:
    def __init__(self, row=None):
        self.row = row

    def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self, row):
        self.row = row
        self.row_factory = None
        self.query = None
        self.params = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, params):
        self.query = query
        self.params = params
        return FakeResult(self.row)


class FeedVarietyApiTests(unittest.TestCase):
    def setUp(self):
        self.user_id = uuid4()
        self.session_id = uuid4()
        self.request_id = uuid4()
        self.requested_at = datetime.now(timezone.utc)

        self.service = FakeVarietyService()
        self.service.result = {
            "request_id": self.request_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "request_type": "show_something_different",
            "requested_at": self.requested_at,
        }

        def current_user(
            authorization: str | None = Header(default=None)
        ):
            if authorization != "Bearer valid-token":
                raise HTTPException(
                    status_code=401,
                    detail="Not authenticated.",
                )

            return {"id": str(self.user_id)}

        self.app = FastAPI()
        self.app.include_router(create_router(current_user))
        self.client = TestClient(self.app)

        self.service_patch = patch(
            "backend.feedback.api.FeedbackService",
            return_value=self.service,
        )
        self.service_patch.start()
        self.addCleanup(self.service_patch.stop)

        self.headers = {
            "Authorization": "Bearer valid-token",
        }

    def test_authentication_is_required(self):
        response = self.client.post(
            "/feedback/variety-requests",
            json={"session_id": str(self.session_id)},
        )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.service.calls, [])

    def test_valid_request_uses_authenticated_user(self):
        response = self.client.post(
            "/feedback/variety-requests",
            headers=self.headers,
            json={"session_id": str(self.session_id)},
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.json()["request_id"],
            str(self.request_id),
        )
        self.assertEqual(
            response.json()["user_id"],
            str(self.user_id),
        )
        self.assertEqual(
            response.json()["session_id"],
            str(self.session_id),
        )
        self.assertEqual(
            response.json()["request_type"],
            "show_something_different",
        )
        self.assertEqual(
            self.service.calls,
            [(self.user_id, self.session_id)],
        )

    def test_client_cannot_inject_user_id(self):
        response = self.client.post(
            "/feedback/variety-requests",
            headers=self.headers,
            json={
                "session_id": str(self.session_id),
                "user_id": str(uuid4()),
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_client_cannot_choose_request_type(self):
        response = self.client.post(
            "/feedback/variety-requests",
            headers=self.headers,
            json={
                "session_id": str(self.session_id),
                "request_type": "not_interested",
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_invalid_session_id_is_rejected(self):
        response = self.client.post(
            "/feedback/variety-requests",
            headers=self.headers,
            json={"session_id": "not-a-uuid"},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_missing_session_id_is_rejected(self):
        response = self.client.post(
            "/feedback/variety-requests",
            headers=self.headers,
            json={},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_unowned_session_returns_not_found(self):
        self.service.result = UnknownSessionError(
            "Viewing session was not found."
        )

        response = self.client.post(
            "/feedback/variety-requests",
            headers=self.headers,
            json={"session_id": str(self.session_id)},
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Viewing session was not found.",
        )

    def test_storage_error_is_sanitized(self):
        self.service.result = RuntimeError(
            "Internal database connection details."
        )

        response = self.client.post(
            "/feedback/variety-requests",
            headers=self.headers,
            json={"session_id": str(self.session_id)},
        )

        self.assertEqual(response.status_code, 503)
        self.assertNotIn(
            "Internal database connection details",
            response.text,
        )


class FeedVarietyRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.user_id = uuid4()
        self.session_id = uuid4()
        self.request_id = uuid4()
        self.requested_at = datetime.now(timezone.utc)

    def test_insert_is_scoped_to_authenticated_session_owner(self):
        from backend.feedback.repository import FeedbackRepository

        row = {
            "request_id": self.request_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "request_type": "show_something_different",
            "requested_at": self.requested_at,
        }
        connection = FakeConnection(row)

        repository = FeedbackRepository(
            connection_factory=lambda: connection
        )

        result = repository.create_variety_request(
            self.user_id,
            self.session_id,
        )

        self.assertEqual(result, row)
        self.assertIn("FROM public.sessions AS sessions", connection.query)
        self.assertIn("sessions.user_id = %s", connection.query)
        self.assertEqual(
            connection.params[1:],
            (self.session_id, self.user_id),
        )

    def test_missing_or_unowned_session_is_rejected(self):
        from backend.feedback.repository import (
            FeedbackRepository,
            UnknownSessionError,
        )

        connection = FakeConnection(None)

        repository = FeedbackRepository(
            connection_factory=lambda: connection
        )

        with self.assertRaises(UnknownSessionError):
            repository.create_variety_request(
                self.user_id,
                self.session_id,
            )


if __name__ == "__main__":
    unittest.main()
