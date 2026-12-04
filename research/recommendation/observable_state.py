"""Translate completed research impressions into the backend's pure user-state utilities."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from backend.user_state.affective_saturation import calculate_affective_saturation
from backend.user_state.recovery_need import calculate_recovery_bonus
from backend.user_state.state import build_user_state
from backend.user_state.topic_saturation import calculate_topic_saturation

from .catalogue import EMOTIONS
from .exposure import ExposureConfig, normalized_exposure

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
TURN_GAP = timedelta(seconds=1)


@dataclass(frozen=True)
class SessionCarryover:
    fatigue_risk: float
    ended_at: datetime


@dataclass(frozen=True)
class CandidateObservables:
    video_id: str
    semantic_saturation: float
    affective_saturation: float
    recovery_bonus: float


@dataclass(frozen=True)
class SessionObservables:
    fatigue_risk: float
    recovery_need: float
    carryover_fatigue: float
    session_watch_ms: int
    recent_watch_ms: int
    recent_mean_watch_ratio: float | None
    watch_ratio_trend: float | None
    recent_pass_rate: float | None
    recent_completion_rate: float | None
    recent_like_rate: float | None
    recent_impressions: int
    observable_likes: int
    consecutive_passes: int
    session_progress: float | None
    available_features: tuple[str, ...]
    candidates: tuple[CandidateObservables, ...]

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, 'available_features': tuple(data['available_features']),
                      'candidates': tuple(CandidateObservables(**row) for row in data['candidates'])})


def affect_profile(record):
    return {'valence': record.valence, 'arousal': record.arousal,
            'emotions': dict(zip(EMOTIONS, record.emotions, strict=True))}


class ObservableSession:
    def __init__(self, catalogue, *, horizon=None, previous=None, session_gap=None, exposure_config=ExposureConfig()):
        if (previous is None) != (session_gap is None):
            raise ValueError('Carryover requires both a previous session and an explicit gap')
        if session_gap is not None and session_gap < timedelta(0):
            raise ValueError('Session gap cannot be negative')
        if horizon is not None and (type(horizon) is not int or horizon < 1):
            raise ValueError('Horizon must be a positive integer')
        self.catalogue = catalogue
        self.exposure_config = exposure_config
        self.horizon = horizon
        self.previous = previous
        self.now = previous.ended_at + session_gap if previous else EPOCH
        self.watch_ms = 0
        self.events = []
        self.feedback = []
        self.watch_duration_available = True

    def record(self, feedback):
        """Map one completed impression to at most one watch exposure and one skip."""
        duration = round(feedback.watch_duration * 1000) if feedback.watch_duration is not None else 0
        self.now += TURN_GAP + timedelta(milliseconds=duration)
        marker = {'video_id': feedback.video_id, 'occurred_at': self.now}
        if duration > 0:
            self.events.append({**marker, 'event_type': 'watch', 'watch_duration_ms': duration})
        if not feedback.completed:
            # Match the mobile skip classification for an unfinished impression.
            ratio = feedback.watch_ratio
            classification = ('unknown' if ratio is None else 'early' if ratio < .25
                              else 'mid' if ratio <= .75 else 'late')
            self.events.append({**marker, 'event_type': 'skip',
                                'metadata': {'skip_classification': classification}})
        self.watch_duration_available &= feedback.watch_duration is not None
        self.watch_ms += duration
        self.feedback.append(feedback)

    def user_state(self):
        return build_user_state(
            self.events, self.watch_ms, self.now,
            previous_fatigue=self.previous.fatigue_risk if self.previous else None,
            elapsed_since_previous_session=self.now - self.previous.ended_at if self.previous else None,
        )

    def carryover(self):
        return SessionCarryover(self.user_state()['fatigue_risk'], self.now)

    def snapshot(self, candidate_ids):
        state = self.user_state()
        recent = self.feedback[-10:]
        ratios = [row.watch_ratio for row in recent if row.watch_ratio is not None]
        likes = [row.liked for row in recent if row.liked is not None]
        passes = 0
        for row in reversed(self.feedback):
            if not row.immediate_pass:
                break
            passes += 1

        candidate_ids = tuple(candidate_ids)
        if self.exposure_config.formulation == 'normalized':
            scores = normalized_exposure(self.catalogue, candidate_ids,
                                         [row.video_id for row in self.feedback], self.exposure_config)
        else:
            scores = self.backend_exposure(candidate_ids, state['watch_exposures'])
        candidates = tuple(
            CandidateObservables(video_id, semantic, affective, calculate_recovery_bonus(
                state['recovery_need'], self.catalogue.records[self.catalogue.id_to_row[video_id]].recovery_suitability))
            for video_id, (semantic, affective) in zip(candidate_ids, scores, strict=True))

        available = ['fatigue_risk', 'recovery_need', 'consecutive_passes',
                     'semantic_saturation', 'affective_saturation', 'recovery_bonus']
        if self.watch_duration_available:
            available.extend(('session_watch_ms', 'recent_watch_ms'))
        if recent:
            available.extend(('recent_pass_rate', 'recent_completion_rate'))
        if ratios:
            available.append('recent_mean_watch_ratio')
        if len(ratios) == 10:
            available.append('watch_ratio_trend')
        if likes:
            available.append('recent_like_rate')
        if self.horizon is not None:
            available.append('session_progress')
        if self.previous is not None:
            available.append('carryover_fatigue')
        return SessionObservables(
            fatigue_risk=state['fatigue_risk'], recovery_need=state['recovery_need'],
            carryover_fatigue=state['carryover_fatigue'], session_watch_ms=self.watch_ms,
            recent_watch_ms=state['recent_watch_ms'],
            recent_mean_watch_ratio=sum(ratios) / len(ratios) if ratios else None,
            watch_ratio_trend=(sum(ratios[-5:]) - sum(ratios[:5])) / 5 if len(ratios) == 10 else None,
            recent_pass_rate=sum(row.immediate_pass for row in recent) / len(recent) if recent else None,
            recent_completion_rate=sum(row.completed for row in recent) / len(recent) if recent else None,
            recent_like_rate=sum(likes) / len(likes) if likes else None,
            recent_impressions=len(recent), observable_likes=len(likes), consecutive_passes=passes,
            session_progress=min(1.0, len(self.feedback) / self.horizon) if self.horizon else None,
            available_features=tuple(available), candidates=tuple(candidates))

    def backend_exposure(self, candidate_ids, exposures):
        exposure_rows = [self.catalogue.id_to_row[row['video_id']] for row in exposures]
        history = self.catalogue.embeddings[exposure_rows].astype(np.float64)
        affect_history = [{**row, 'affect': affect_profile(self.catalogue.records[index])}
                          for row, index in zip(exposures, exposure_rows)]
        for video_id in candidate_ids:
            index = self.catalogue.id_to_row[video_id]
            item = self.catalogue.records[index]
            vector = self.catalogue.embeddings[index].astype(np.float64)
            if exposures:
                similarities = np.clip((history @ vector) /
                                       (np.linalg.norm(history, axis=1) * np.linalg.norm(vector)), -1, 1)
            else:
                similarities = ()
            semantic = calculate_topic_saturation(
                [{**row, 'similarity': float(score)} for row, score in zip(exposures, similarities)])
            affective = calculate_affective_saturation(affect_profile(item), affect_history)
            yield semantic, affective
