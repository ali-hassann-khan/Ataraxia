"""Closed-loop reward components from public pre-decision costs and actual feedback."""
from dataclasses import dataclass
import math
from numbers import Real
from sys import float_info

from .observable_state import CandidateObservables
from .policy import Feedback, PolicyState


def validate_unit(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be finite and in [0, 1]')


@dataclass(frozen=True)
class RewardConfig:
    beta: float = 0.2
    lambda_sem: float = 0.0
    lambda_aff: float = 0.0

    def __post_init__(self):
        validate_unit(self.beta, 'beta')
        for name in ('lambda_sem', 'lambda_aff'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= float_info.max:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not math.isfinite(float(self.lambda_sem) + float(self.lambda_aff)):
            raise ValueError('The sum of penalty weights must be finite')


@dataclass(frozen=True)
class RewardResult:
    engagement_reward: float
    semantic_cost: float
    affective_cost: float
    scalar_reward: float
    like_missing: bool


def selected_costs(state: PolicyState, video_id: str) -> CandidateObservables:
    if state.observables is None:
        raise ValueError('Reward calculation requires pre-decision observables')
    for candidate in state.observables.candidates:
        if candidate.video_id == video_id:
            return candidate
    raise ValueError(f'No pre-decision observable costs for {video_id!r}')


def calculate_reward(feedback: Feedback, costs: CandidateObservables,
                     config: RewardConfig = RewardConfig()) -> RewardResult:
    if feedback.video_id != costs.video_id:
        raise ValueError('Feedback and pre-decision candidate costs must have the same video ID')
    validate_unit(feedback.watch_ratio, 'watch ratio')
    validate_unit(costs.semantic_saturation, 'semantic cost')
    validate_unit(costs.affective_saturation, 'affective cost')
    if feedback.liked is not None and not isinstance(feedback.liked, bool):
        raise ValueError('Like feedback must be boolean or missing')
    missing = feedback.liked is None
    q = float(feedback.watch_ratio)
    engagement = q if missing else (1 - config.beta) * q + config.beta * int(feedback.liked)
    semantic, affective = costs.semantic_saturation, costs.affective_saturation
    return RewardResult(engagement, semantic, affective,
                        engagement - config.lambda_sem * semantic - config.lambda_aff * affective,
                        missing)


def add_reward_options(parser):
    parser.add_argument('--reward', action='store_true', help='Log Phase 2 reward components')
    defaults = RewardConfig()
    parser.add_argument('--beta', type=float, default=defaults.beta)
    parser.add_argument('--lambda-sem', type=float, default=defaults.lambda_sem)
    parser.add_argument('--lambda-aff', type=float, default=defaults.lambda_aff)


def reward_from_args(parser, args):
    try:
        config = RewardConfig(args.beta, args.lambda_sem, args.lambda_aff)
    except ValueError as error:
        parser.error(str(error))
    if not args.reward and config != RewardConfig():
        parser.error('Reward weights require --reward')
    return config if args.reward else None
