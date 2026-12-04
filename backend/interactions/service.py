
"""Service layer for feed interaction ingestion."""

import os
from uuid import UUID

from .repository import InteractionRepository


class InteractionService:
    """Coordinates interaction operations for an authenticated user."""

    def __init__(self, repository=None):
        self.repository = repository or InteractionRepository()

    def register_session(self, user_id: UUID, session_id: UUID) -> UUID:
        """Register a viewing session for the authenticated user."""
        return self.repository.register_session(
            session_id=session_id,
            user_id=user_id,
        )

    def close_session(self, user_id: UUID, session_id: UUID, *, adaptive=False):
        """Close a viewing session owned by the authenticated user."""
        if adaptive or os.getenv('ATARAXIA_ADAPTIVE_FEED','').lower() in ('1','true'):
            from ..recommendation.adaptive_feed import close
            return close(self.repository,user_id,session_id)
        return self.repository.close_session(
            session_id=session_id,
            user_id=user_id,
        )

    def ingest_batch(self, user_id: UUID, events):
        """Persist a batch of events atomically."""
        if any(e.metadata.get('decision_id') for e in events):
            from ..recommendation.adaptive_feed import ingest
            return ingest(self.repository,user_id,events)
        return self.repository.insert_batch(
            user_id=user_id,
            events=events,
        )
