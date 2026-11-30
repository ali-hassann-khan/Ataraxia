"""FastAPI routes for authenticated feedback and feed variety requests."""

from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, HTTPException, status
from psycopg_pool import PoolTimeout

from .models import (
    FeedVarietyRequest,
    FeedVarietyRequestResponse,
    FeedbackBatchStateRequest,
    FeedbackBatchStateResponse,
    SessionSatisfactionSurvey,
    SessionSatisfactionSurveyResponse,
)
from .repository import UnknownSessionError, UnknownVideoError
from .service import FeedbackService


def create_router(current_user):
    """Create feedback routes using the application's auth dependency."""

    router = APIRouter(
        prefix="/feedback",
        tags=["Feedback"],
    )

    def get_service():
        return FeedbackService()

    def get_authenticated_user_id(user=Depends(current_user)):
        try:
            return UUID(str(user["id"]))
        except (KeyError, TypeError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authenticated user.",
            )

    def handle_repository_error(error):
        if isinstance(error, UnknownVideoError):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(error),
            )

        if isinstance(error, UnknownSessionError):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Viewing session was not found.",
            )

        if isinstance(error, (psycopg.Error, PoolTimeout)):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Feedback storage is temporarily unavailable.",
            )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Feedback storage is temporarily unavailable.",
        )

    @router.post(
        "/batch-state",
        response_model=FeedbackBatchStateResponse,
    )
    def get_batch_state(
        request: FeedbackBatchStateRequest,
        user_id: UUID = Depends(get_authenticated_user_id),
        service: FeedbackService = Depends(get_service),
    ):
        try:
            states = service.get_states(
                user_id=user_id,
                video_ids=request.video_ids,
            )
        except Exception as error:
            handle_repository_error(error)

        return FeedbackBatchStateResponse(states=states)

    @router.post(
        "/variety-requests",
        response_model=FeedVarietyRequestResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_variety_request(
        request: FeedVarietyRequest,
        user_id: UUID = Depends(get_authenticated_user_id),
        service: FeedbackService = Depends(get_service),
    ):
        try:
            result = service.create_variety_request(
                user_id=user_id,
                session_id=request.session_id,
            )
        except Exception as error:
            handle_repository_error(error)

        return FeedVarietyRequestResponse(**result)

    @router.post(
        "/session-satisfaction",
        response_model=SessionSatisfactionSurveyResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_session_satisfaction_survey(
        request: SessionSatisfactionSurvey,
        user_id: UUID = Depends(get_authenticated_user_id),
        service: FeedbackService = Depends(get_service),
    ):
        try:
            result = service.create_session_satisfaction_survey(
                user_id=user_id,
                session_id=request.session_id,
                recommendation_satisfaction=request.recommendation_satisfaction,
                content_repetitiveness=request.content_repetitiveness,
                perceived_feed_control=request.perceived_feed_control,
            )
        except Exception as error:
            handle_repository_error(error)

        return SessionSatisfactionSurveyResponse(**result)

    return router
