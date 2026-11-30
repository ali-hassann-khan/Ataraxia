from datetime import datetime, timezone
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from backend.feedback.api import create_router
from backend.feedback.repository import UnknownSessionError


class FakeSurveyService:
    def __init__(self):
        self.calls = []
        self.result = None

    def create_session_satisfaction_survey(
        self,
        user_id,
        session_id,
        recommendation_satisfaction,
        content_repetitiveness,
        perceived_feed_control,
    ):
        self.calls.append((
            user_id,
            session_id,
            recommendation_satisfaction,
            content_repetitiveness,
            perceived_feed_control,
        ))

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


class SessionSatisfactionApiTests(unittest.TestCase):
    def setUp(self):
        self.user_id = uuid4()
        self.session_id = uuid4()
        self.survey_id = uuid4()
        self.submitted_at = datetime.now(timezone.utc)

        self.service = FakeSurveyService()
        self.service.result = {
            "survey_id": self.survey_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "recommendation_satisfaction": 4,
            "content_repetitiveness": 2,
            "perceived_feed_control": 5,
            "submitted_at": self.submitted_at,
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

        self.payload = {
            "session_id": str(self.session_id),
            "recommendation_satisfaction": 4,
            "content_repetitiveness": 2,
            "perceived_feed_control": 5,
        }

    def test_authentication_is_required(self):
        response = self.client.post(
            "/feedback/session-satisfaction",
            json=self.payload,
        )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.service.calls, [])

    def test_valid_survey_uses_authenticated_user(self):
        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 201)

        data = response.json()

        self.assertEqual(data["survey_id"], str(self.survey_id))
        self.assertEqual(data["user_id"], str(self.user_id))
        self.assertEqual(data["session_id"], str(self.session_id))
        self.assertEqual(data["recommendation_satisfaction"], 4)
        self.assertEqual(data["content_repetitiveness"], 2)
        self.assertEqual(data["perceived_feed_control"], 5)
        self.assertEqual(
            datetime.fromisoformat(data["submitted_at"].replace("Z", "+00:00")),
            self.submitted_at,
        )

        self.assertEqual(
            self.service.calls,
            [(self.user_id, self.session_id, 4, 2, 5)],
        )

    def test_rating_boundaries_are_accepted(self):
        payload = {
            "session_id": str(self.session_id),
            "recommendation_satisfaction": 1,
            "content_repetitiveness": 5,
            "perceived_feed_control": 1,
        }

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 201)

    def test_rating_below_one_is_rejected(self):
        payload = dict(self.payload)
        payload["recommendation_satisfaction"] = 0

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_rating_above_five_is_rejected(self):
        payload = dict(self.payload)
        payload["content_repetitiveness"] = 6

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_non_integer_rating_is_rejected(self):
        payload = dict(self.payload)
        payload["perceived_feed_control"] = 3.5

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_boolean_rating_is_rejected(self):
        payload = dict(self.payload)
        payload["recommendation_satisfaction"] = True

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_client_cannot_inject_user_id(self):
        payload = dict(self.payload)
        payload["user_id"] = str(uuid4())

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_client_cannot_inject_survey_id(self):
        payload = dict(self.payload)
        payload["survey_id"] = str(uuid4())

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_client_cannot_inject_timestamp(self):
        payload = dict(self.payload)
        payload["submitted_at"] = self.submitted_at.isoformat()

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_missing_rating_is_rejected(self):
        payload = dict(self.payload)
        del payload["content_repetitiveness"]

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_invalid_session_id_is_rejected(self):
        payload = dict(self.payload)
        payload["session_id"] = "not-a-uuid"

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=payload,
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.service.calls, [])

    def test_unowned_session_returns_not_found(self):
        self.service.result = UnknownSessionError(
            "Viewing session was not found."
        )

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 404)

    def test_storage_error_is_sanitized(self):
        self.service.result = RuntimeError(
            "Internal database connection details."
        )

        response = self.client.post(
            "/feedback/session-satisfaction",
            headers=self.headers,
            json=self.payload,
        )

        self.assertEqual(response.status_code, 503)
        self.assertNotIn(
            "Internal database connection details",
            response.text,
        )


class SessionSatisfactionRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.user_id = uuid4()
        self.session_id = uuid4()
        self.survey_id = uuid4()
        self.submitted_at = datetime.now(timezone.utc)

    def test_insert_is_scoped_to_authenticated_session_owner(self):
        from backend.feedback.repository import FeedbackRepository

        row = {
            "survey_id": self.survey_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "recommendation_satisfaction": 4,
            "content_repetitiveness": 2,
            "perceived_feed_control": 5,
            "submitted_at": self.submitted_at,
        }

        connection = FakeConnection(row)
        repository = FeedbackRepository(
            connection_factory=lambda: connection
        )

        result = repository.create_session_satisfaction_survey(
            self.user_id,
            self.session_id,
            4,
            2,
            5,
        )

        self.assertEqual(result, row)
        self.assertIn(
            "FROM public.sessions AS sessions",
            connection.query,
        )
        self.assertIn(
            "sessions.user_id = %s",
            connection.query,
        )
        self.assertIn(
            "ON CONFLICT (session_id)",
            connection.query,
        )
        self.assertIn(
            "DO UPDATE SET",
            connection.query,
        )
        self.assertEqual(
            connection.params,
            (
                connection.params[0],
                4,
                2,
                5,
                self.session_id,
                self.user_id,
            ),
        )

    def test_missing_or_unowned_session_is_rejected(self):
        from backend.feedback.repository import FeedbackRepository

        connection = FakeConnection(None)
        repository = FeedbackRepository(
            connection_factory=lambda: connection
        )

        with self.assertRaises(UnknownSessionError):
            repository.create_session_satisfaction_survey(
                self.user_id,
                self.session_id,
                4,
                2,
                5,
            )


if __name__ == "__main__":
    unittest.main()
