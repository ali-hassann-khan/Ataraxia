"""Optional served-impression exposure using normalized recency weights."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .catalogue import EMOTIONS


@dataclass(frozen=True)
class ExposureConfig:
    formulation: str = 'backend'
    k: int = 10
    gamma: float = 0.2
    alpha: float = 1.0

    def __post_init__(self):
        if self.formulation not in ('backend', 'normalized'):
            raise ValueError('formulation must be backend or normalized')
        if type(self.k) is not int or self.k <= 0:
            raise ValueError('k must be a positive integer')
        for name, upper in (('gamma', np.finfo(float).max), ('alpha', 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= upper:
                raise ValueError(f'{name} must be finite and in [0, {upper}]')


def annotation(record):
    """Return normalized emotions and VA, or None for missing/invalid annotations."""
    try:
        emotions = np.asarray(record.emotions, dtype=float)
        valence, arousal = float(record.valence), float(record.arousal)
    except (AttributeError, TypeError, ValueError):
        return None
    if (emotions.shape != (len(EMOTIONS),) or not np.isfinite(emotions).all()
            or np.any((emotions < 0) | (emotions > 1))
            or not isfinite(valence) or not -1 <= valence <= 1
            or not isfinite(arousal) or not 0 <= arousal <= 1):
        return None
    total = emotions.sum()
    if not .99 - 1e-9 <= total <= 1.01 + 1e-9:
        return None
    return emotions / total, np.array(((valence + 1) / 2, arousal))


def js_distance(left, right):
    midpoint = (left + right) / 2
    divergence = np.zeros_like(midpoint)
    for probabilities in (left, right):
        positive = probabilities > 0
        divergence[positive] += probabilities[positive] * np.log2(
            probabilities[positive] / midpoint[positive])
    return np.sqrt(np.clip(divergence.sum(axis=-1) / 2, 0, 1))


def normalize_weights(similarities, ages, gamma):
    """Rebase exponents after filtering to avoid all weights underflowing."""
    if not len(ages):
        return 0.0
    with np.errstate(over='ignore'):
        weights = np.exp(-float(gamma) * (ages - ages.min()))
    return float(np.clip(np.average(similarities, weights=weights), 0, 1))


def normalized_exposure(catalogue, candidate_ids, served_ids, config):
    history = list(reversed(served_ids[-config.k:]))
    ages = np.arange(len(history))
    history_rows = [catalogue.id_to_row[video_id] for video_id in history]
    vectors = catalogue.embeddings[history_rows].astype(float)
    history_norm = np.linalg.norm(vectors, axis=1)
    profiles = [annotation(catalogue.records[row]) for row in history_rows]
    valid = np.array([profile is not None for profile in profiles], dtype=bool)
    if valid.any():
        pe, va = map(np.asarray, zip(*(p for p in profiles if p is not None)))

    for video_id in candidate_ids:
        index = catalogue.id_to_row[video_id]
        candidate = annotation(catalogue.records[index])
        if candidate is None:
            raise ValueError(f'Missing or invalid affect annotation for candidate {video_id!r}')
        vector = catalogue.embeddings[index].astype(float)
        cosine = np.clip((vectors @ vector) / (history_norm * np.linalg.norm(vector)), 0, 1)
        affect = 0.0
        if valid.any():
            ce, cv = candidate
            emotion_distance = js_distance(np.broadcast_to(ce, pe.shape), pe)
            va_distance = np.linalg.norm(va - cv, axis=1) / np.sqrt(2)
            similarity = 1 - config.alpha * emotion_distance - (1 - config.alpha) * va_distance
            affect = normalize_weights(similarity, ages[valid], config.gamma)
        yield normalize_weights(cosine, ages, config.gamma), affect
