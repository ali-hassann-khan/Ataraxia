"""Phase 6 policies using the existing LinUCB update and action resolver."""
from dataclasses import dataclass

import numpy as np

from .learning import ACTIONS, GLOBAL_FEATURES, ITEM_FEATURES, EncodedState, LinUCB, encode

FEATURES = ('intercept', *GLOBAL_FEATURES, *ITEM_FEATURES)
REMOVED = {
    'ContextFree': frozenset(FEATURES[1:]),
    'NoFatigueRecovery': frozenset(('fatigue', 'recovery_need')),
    'NoBehaviour': frozenset((
        'watch_ratio', 'watch_trend', 'pass_rate', 'completion_rate', 'like_rate', 'pass_streak',
        'recent_impressions', 'watch_available', 'trend_available', 'pass_available',
        'completion_available', 'like_available',
    )),
    'NoExposure': frozenset((
        'semantic_cost', 'affective_cost', 'category_exposure', 'category_exposure_available',
        'affect_exposure_available', 'affect_valence', 'affect_arousal',
    )),
}


class AblatedLinUCB(LinUCB):
    def __init__(self, variant, config):
        super().__init__(config)
        self.features = tuple(name for name in FEATURES if name not in REMOVED[variant])
        self.indices = tuple(FEATURES.index(name) for name in self.features)
        self.inverse = self.inverse[:, self.indices, :][:, :, self.indices].copy()
        self.b = self.b[:, self.indices].copy()

    def project(self, encoded):
        return EncodedState(encoded.rows[:, self.indices], encoded.mask)

    def select_pool(self, state):
        return self.select_encoded(self.project(encode(state)))

    def update(self, encoded, action, reward):
        super().update(self.project(encoded), action, reward)


@dataclass(frozen=True)
class MatchedMixture:
    target: tuple[float, ...]
    seed: int

    def __post_init__(self):
        weights = np.asarray(self.target, dtype=float)
        if (weights.shape != (ACTIONS,) or not np.isfinite(weights).all()
                or (weights < 0).any() or not np.isclose(weights.sum(), 1.)):
            raise ValueError('Expected four nonnegative action probabilities summing to one')

    def probabilities(self, availability):
        mask = np.asarray(availability, dtype=bool)
        if mask.shape != (ACTIONS,) or not mask.any():
            raise ValueError('No mixture action available')
        weights = np.where(mask, self.target, 0.)
        total = weights.sum()
        return (weights / total, False) if total else (mask / mask.sum(), True)

    def select_pool(self, state):
        probabilities, _ = self.probabilities(state.availability)
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(state.step,)))
        return int(rng.choice(ACTIONS, p=probabilities))
