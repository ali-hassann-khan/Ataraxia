
"""Assembly of user-level state signals for Ataraxia."""

from datetime import timedelta

from backend.user_state.fatigue import (
    calculate_current_fatigue,
    calculate_carryover,
    calculate_fatigue,
)
from backend.user_state.interaction_history import (
    aggregate_interaction_history,
)
from backend.user_state.recovery_need import (
    calculate_recovery_need,
)


def build_user_state(
    events,
    session_watch_ms,
    now,
    previous_fatigue=None,
    elapsed_since_previous_session=None,
):
    """
    Build the user-level state from interaction history.

    Previous-session fatigue is optional. If it is unavailable,
    carryover fatigue defaults to zero.

    Interest-model outputs are deliberately not included here.
    Topic and affective saturation are candidate-level signals
    and are calculated separately.
    """

    if previous_fatigue is None:
        if elapsed_since_previous_session is not None:
            raise ValueError(
                "Elapsed time requires previous-session fatigue."
            )

        carryover_fatigue = 0.0

    else:
        if elapsed_since_previous_session is None:
            raise ValueError(
                "Elapsed time is required when previous fatigue is provided."
            )

        if not isinstance(
            elapsed_since_previous_session,
            timedelta,
        ):
            raise TypeError(
                "Elapsed time must be a timedelta."
            )

        carryover_fatigue = calculate_carryover(
            previous_fatigue,
            elapsed_since_previous_session,
        )

    history = aggregate_interaction_history(
        events=events,
        session_watch_ms=session_watch_ms,
        now=now,
    )

    current_fatigue = calculate_current_fatigue(
        session_watch_ms=history["session_watch_ms"],
        recent_watch_ms=history["recent_watch_ms"],
        recent_departures=history["recent_departures"],
    )

    fatigue_risk = calculate_fatigue(
        current_fatigue=current_fatigue,
        carryover_fatigue=carryover_fatigue,
    )

    recovery_need = calculate_recovery_need(
        fatigue_risk
    )

    user_state = {
        "session_watch_ms": history["session_watch_ms"],
        "recent_watch_ms": history["recent_watch_ms"],
        "recent_departures": history["recent_departures"],
        "watch_exposures": history["watch_exposures"],
        "current_fatigue": current_fatigue,
        "carryover_fatigue": carryover_fatigue,
        "fatigue_risk": fatigue_risk,
        "recovery_need": recovery_need,
    }

    return user_state
