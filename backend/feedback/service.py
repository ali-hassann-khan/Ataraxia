"""Service layer for persistent video feedback and feed variety requests."""

from uuid import UUID

from .repository import FeedbackRepository


class FeedbackService:
    """Coordinates feedback operations for an authenticated user."""

    def __init__(self, repository=None):
        self.repository = repository or FeedbackRepository()

    def get_states(self, user_id: UUID, video_ids):
        return self.repository.get_states(
            user_id=user_id,
            video_ids=video_ids,
        )

    def create_variety_request(self, user_id: UUID, session_id: UUID):
        """Record a feed-level variety request for an owned session."""
        return self.repository.create_variety_request(
            user_id=user_id,
            session_id=session_id,
        )


    def create_session_satisfaction_survey(
        self,
        user_id: UUID,
        session_id: UUID,
        recommendation_satisfaction: int,
        content_repetitiveness: int,
        perceived_feed_control: int,
    ):
        """Persist satisfaction ratings for an owned viewing session."""

        return self.repository.create_session_satisfaction_survey(
            user_id=user_id,
            session_id=session_id,
            recommendation_satisfaction=recommendation_satisfaction,
            content_repetitiveness=content_repetitiveness,
            perceived_feed_control=perceived_feed_control,
        )
