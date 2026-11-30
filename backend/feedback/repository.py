"""PostgreSQL repository for video feedback and feed variety requests."""

from uuid import UUID, uuid4

from psycopg.rows import dict_row

from ..video_data.db_pool import get_connection


class UnknownVideoError(ValueError):
    """Raised when feedback references an unknown video."""


class UnknownSessionError(ValueError):
    """Raised when a viewing session does not belong to the user."""


class SessionSurveyError(ValueError):
    """Raised when a session survey cannot be associated with its owner."""


class FeedbackRepository:
    def __init__(self, connection_factory=None):
        self.connection_factory = connection_factory or get_connection

    def get_states(self, user_id, video_ids):
        """Return current feedback states, preserving requested video order."""

        user_id = UUID(str(user_id))

        if not video_ids:
            return []

        with self.connection_factory() as conn:
            conn.row_factory = dict_row

            video_rows = conn.execute(
                """
                SELECT video_id
                FROM public.videos
                WHERE video_id = ANY(%s::text[])
                """,
                (video_ids,),
            ).fetchall()

            existing_video_ids = {
                row["video_id"] for row in video_rows
            }

            if existing_video_ids != set(video_ids):
                raise UnknownVideoError(
                    "One or more requested videos do not exist."
                )

            feedback_rows = conn.execute(
                """
                SELECT video_id, is_liked
                FROM public.user_video_feedback
                WHERE user_id = %s
                  AND video_id = ANY(%s::text[])
                """,
                (user_id, video_ids),
            ).fetchall()

        feedback_by_video = {
            row["video_id"]: row["is_liked"]
            for row in feedback_rows
        }

        states = []

        for video_id in video_ids:
            has_feedback = video_id in feedback_by_video

            states.append({
                "video_id": video_id,
                "is_liked": (
                    feedback_by_video[video_id]
                    if has_feedback
                    else False
                ),
                "has_feedback": has_feedback,
            })

        return states

    def create_variety_request(self, user_id, session_id):
        """Insert a request only if the session belongs to the user."""

        user_id = UUID(str(user_id))
        session_id = UUID(str(session_id))
        request_id = uuid4()

        with self.connection_factory() as conn:
            conn.row_factory = dict_row

            row = conn.execute(
                """
                INSERT INTO public.feed_variety_requests (
                    request_id,
                    user_id,
                    session_id,
                    request_type,
                    requested_at
                )
                SELECT
                    %s,
                    sessions.user_id,
                    sessions.session_id,
                    'show_something_different',
                    now()
                FROM public.sessions AS sessions
                WHERE sessions.session_id = %s
                  AND sessions.user_id = %s
                RETURNING
                    request_id,
                    user_id,
                    session_id,
                    request_type,
                    requested_at
                """,
                (request_id, session_id, user_id),
            ).fetchone()

        if row is None:
            raise UnknownSessionError(
                "Viewing session was not found."
            )

        return row


    def create_session_satisfaction_survey(
        self,
        user_id,
        session_id,
        recommendation_satisfaction,
        content_repetitiveness,
        perceived_feed_control,
    ):
        """Insert or safely update the single survey associated with a session."""

        user_id = UUID(str(user_id))
        session_id = UUID(str(session_id))
        survey_id = uuid4()

        with self.connection_factory() as conn:
            conn.row_factory = dict_row

            row = conn.execute(
                """
                INSERT INTO public.session_satisfaction_surveys (
                    survey_id,
                    user_id,
                    session_id,
                    recommendation_satisfaction,
                    content_repetitiveness,
                    perceived_feed_control,
                    submitted_at
                )
                SELECT
                    %s,
                    sessions.user_id,
                    sessions.session_id,
                    %s,
                    %s,
                    %s,
                    now()
                FROM public.sessions AS sessions
                WHERE sessions.session_id = %s
                  AND sessions.user_id = %s
                ON CONFLICT (session_id)
                DO UPDATE SET
                    recommendation_satisfaction =
                        EXCLUDED.recommendation_satisfaction,
                    content_repetitiveness =
                        EXCLUDED.content_repetitiveness,
                    perceived_feed_control =
                        EXCLUDED.perceived_feed_control,
                    submitted_at = now()
                RETURNING
                    survey_id,
                    user_id,
                    session_id,
                    recommendation_satisfaction,
                    content_repetitiveness,
                    perceived_feed_control,
                    submitted_at
                """,
                (
                    survey_id,
                    recommendation_satisfaction,
                    content_repetitiveness,
                    perceived_feed_control,
                    session_id,
                    user_id,
                ),
            ).fetchone()

        if row is None:
            raise UnknownSessionError(
                "Viewing session was not found."
            )

        return row
