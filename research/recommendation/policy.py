"""Public decision snapshots and reference policies for research evaluation."""
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol

import numpy as np

from .four_pools import POOL_ORDER
from .observable_state import SessionObservables
from .retrieval import AffectFeatures, Candidate, StrategyEligibility


@dataclass(frozen=True)
class Feedback:
    video_id: str
    watch_duration: float
    watch_ratio: float
    completed: bool
    immediate_pass: bool
    liked: bool | None


@dataclass(frozen=True)
class PolicyState:
    """A pre-decision snapshot. Actions index pools in Stage 4C order."""

    step: int
    categories: tuple[str, ...]
    recent_feedback: tuple[Feedback, ...]
    served_ids: tuple[str, ...]
    stm_vector: tuple[float, ...]
    ltm_vector: tuple[float, ...]
    category_exposure: tuple[tuple[str, float], ...]
    affect_exposure: tuple[float, ...]
    pools: tuple[tuple[Candidate, ...], ...]
    union_stm_scores: tuple[tuple[str, float], ...]
    observables: SessionObservables | None = None

    @property
    def availability(self) -> tuple[bool, bool, bool, bool]:
        current, stable, recovery, diverse = self.pools
        return bool(current), bool(stable), bool(recovery), bool(diverse)

    @property
    def candidate_union(self):
        """Unique IDs mapped to immutable (action index, candidate) memberships."""
        union = {}
        for index, pool in enumerate(self.pools):
            for candidate in pool:
                union.setdefault(candidate.video_id, []).append((index, candidate))
        return {video_id: tuple(memberships) for video_id, memberships in union.items()}

    @classmethod
    def from_dict(cls, data):
        """Restore a JSON decision snapshot produced by dataclasses.asdict."""
        def candidate(row):
            affect = row['affect']
            eligibility = row['eligibility']
            return Candidate(**{**row, 'affect': AffectFeatures(**{
                **affect, 'emotions': tuple(affect['emotions'])}),
                'eligibility': StrategyEligibility(**{
                    **eligibility, 'reasons': tuple(eligibility['reasons'])})})

        return cls(data['step'], tuple(data['categories']),
                   tuple(Feedback(**row) for row in data['recent_feedback']),
                   tuple(data['served_ids']), tuple(data['stm_vector']), tuple(data['ltm_vector']),
                   tuple(map(tuple, data['category_exposure'])), tuple(data['affect_exposure']),
                   tuple(tuple(map(candidate, pool)) for pool in data['pools']),
                   tuple(map(tuple, data['union_stm_scores'])),
                   SessionObservables.from_dict(data['observables']) if data.get('observables') else None)


class PoolSelector(Protocol):
    def select_pool(self, state: PolicyState) -> int: ...


class UnionReranker(Protocol):
    def select_video(self, state: PolicyState) -> str: ...


@dataclass(frozen=True)
class Decision:
    action: int | None
    video_id: str


def decide(policy: PoolSelector | UnionReranker, state: PolicyState) -> Decision | None:
    if not any(state.availability):
        return None
    if hasattr(policy, 'select_pool'):
        action = policy.select_pool(state)
        if (isinstance(action, bool) or not isinstance(action, Integral)
                or not 0 <= action < len(state.pools) or not state.availability[action]):
            raise ValueError(f'Invalid or unavailable pool action: {action!r}')
        return Decision(int(action), state.pools[action][0].video_id)
    video_id = policy.select_video(state)
    if video_id not in state.candidate_union:
        raise ValueError(f'Video outside the candidate union: {video_id!r}')
    return Decision(None, video_id)


class RelevanceOnly:
    def select_video(self, state: PolicyState) -> str:
        return min(state.union_stm_scores, key=lambda pair: (-pair[1], pair[0]))[0]


@dataclass(frozen=True)
class FixedPool:
    action: int

    def __post_init__(self):
        if type(self.action) is not int or not 0 <= self.action < 4:
            raise ValueError('Expected a fixed action index from 0 to 3')

    def select_pool(self, state: PolicyState) -> int:
        return self.action if state.availability[self.action] else state.availability.index(True)


@dataclass(frozen=True)
class UniformAvailable:
    seed: int

    def select_pool(self, state: PolicyState) -> int:
        # A separate, step-keyed stream also makes random snapshot replay order-independent.
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(state.step,)))
        return int(rng.choice([i for i, available in enumerate(state.availability) if available]))


def policies(profile_seed, environment_seed):
    # Domain separate from simulator seeds, and independent of evaluation order.
    seed = int(np.random.SeedSequence([5105, profile_seed, environment_seed]).generate_state(1)[0])
    return {'Relevance': RelevanceOnly(),
            **{name: FixedPool(index) for index, name in enumerate(POOL_ORDER)},
            'Uniform': UniformAvailable(seed)}
