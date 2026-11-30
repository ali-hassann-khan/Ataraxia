"""Deterministic non-RL selectors over the available Stage 4C pool heads."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real

from .four_pools import POOL_ORDER

CURRENT, STABLE, RECOVERY, DIVERSE = range(len(POOL_ORDER))


@dataclass(frozen=True)
class PoolHead:
    action: int
    video_id: str
    relevance: float
    semantic: float
    affective: float
    suitability: float


def pool_heads(state):
    if state.observables is None:
        raise ValueError('Adaptive selection requires observable candidate costs')
    costs = {row.video_id: row for row in state.observables.candidates}
    relevance = dict(state.union_stm_scores)
    heads = {}
    for action, pool in enumerate(state.pools):
        if pool:
            candidate = pool[0]
            vid = candidate.video_id
            if vid not in costs or vid not in relevance:
                raise ValueError(f'Missing pre-decision features for {vid}')
            heads[action] = PoolHead(action, vid, relevance[vid], costs[vid].semantic_saturation,
                                     costs[vid].affective_saturation, candidate.affect.recovery_suitability)
    return heads


@dataclass(frozen=True)
class DiversityGreedy:
    lambda_sem: float = .2
    lambda_aff: float = 0.

    def __post_init__(self):
        for weight in (self.lambda_sem, self.lambda_aff):
            if (isinstance(weight, bool) or not isinstance(weight, Real)
                    or not 0 <= weight <= 1):
                raise ValueError('Greedy penalty weights must be finite and in [0, 1]')

    def best(self, heads):
        def key(head):
            score = head.relevance - self.lambda_sem * head.semantic - self.lambda_aff * head.affective
            return -score, head.video_id, head.action
        return min(heads, key=key).action

    def select_pool(self, state):
        return self.best(pool_heads(state).values())


@dataclass(frozen=True)
class AdaptiveThresholds:
    fatigue: float = .20
    recovery_need: float = .20
    recovery_suitability: float = .60
    max_relevance_drop: float = .15
    recent_pass_rate: float = .50
    watch_ratio_drop: float = .15
    consecutive_passes: int = 2
    min_recent_impressions: int = 5
    semantic_saturation: float = .75
    affective_saturation: float = .75

    def __post_init__(self):
        for name in ('consecutive_passes', 'min_recent_impressions'):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 10:
                raise ValueError(f'{name} must be an integer in [1, 10]')
        for name, value in vars(self).items():
            if name in ('consecutive_passes', 'min_recent_impressions'):
                continue
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not 0 <= value <= 1 or not isfinite(value)):
                raise ValueError(f'{name} must be finite and in [0, 1]')


@dataclass(frozen=True)
class AdaptiveChoice:
    action: int
    reason: str
    fallback_from: tuple[int, ...] = ()


@dataclass(frozen=True)
class RuleAdaptive:
    thresholds: AdaptiveThresholds = AdaptiveThresholds()
    balance: DiversityGreedy = DiversityGreedy(.2, .2)

    def explain(self, state):
        heads = pool_heads(state)
        obs, t = state.observables, self.thresholds
        if CURRENT not in heads:
            return AdaptiveChoice(self.balance.best(heads.values()), 'current_unavailable', (CURRENT,))
        current = heads[CURRENT]

        def relevant(head):
            return head.relevance >= current.relevance - t.max_relevance_drop

        strained = (obs.consecutive_passes >= t.consecutive_passes
                    or (obs.recent_impressions >= t.min_recent_impressions
                        and obs.recent_pass_rate is not None and obs.recent_pass_rate >= t.recent_pass_rate)
                    or (obs.watch_ratio_trend is not None and obs.watch_ratio_trend <= -t.watch_ratio_drop))
        fallback = []
        if strained and obs.fatigue_risk >= t.fatigue and obs.recovery_need >= t.recovery_need:
            recovery = heads.get(RECOVERY)
            if recovery and relevant(recovery) and recovery.suitability >= t.recovery_suitability:
                return AdaptiveChoice(RECOVERY, 'recovery')
            fallback.append(RECOVERY)

        if current.semantic >= t.semantic_saturation or current.affective >= t.affective_saturation:
            diverse = heads.get(DIVERSE)
            if (diverse and relevant(diverse)
                    and diverse.semantic + diverse.affective < current.semantic + current.affective):
                return AdaptiveChoice(DIVERSE, 'lower_exposure', tuple(fallback))
            fallback.append(DIVERSE)

        eligible = [heads[action] for action in (CURRENT, STABLE)
                    if action in heads and relevant(heads[action])]
        return AdaptiveChoice(self.balance.best(eligible), 'balanced_interest', tuple(fallback))

    def select_pool(self, state):
        return self.explain(state).action
