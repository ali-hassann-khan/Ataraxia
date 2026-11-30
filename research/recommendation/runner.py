"""Shared public feedback and policy execution for research sessions."""
from numbers import Real

import numpy as np

from .exposure import ExposureConfig
from .ltm import LongTermMemory
from .observable_state import ObservableSession
from .policy import Feedback, PolicyState, decide
from .reward import RewardConfig, calculate_reward, selected_costs
from .stm import ShortTermMemory


class InteractionRunner:
    def __init__(self, catalogue, retriever, onboarding, categories, *,
                 simulator=None, observation=None, ltm=None, horizon=None,
                 previous_session=None, session_gap=None, include_observables=True,
                 reward_config: RewardConfig | None = None, exposure_config=ExposureConfig()):
        self.catalogue = catalogue
        self.retriever = retriever
        self.stm = ShortTermMemory(catalogue, onboarding)
        self.ltm = ltm if ltm is not None else LongTermMemory(catalogue, onboarding)
        self.categories = tuple(categories)
        self._simulator = simulator
        self.observation = observation
        self.feedback = []
        if reward_config is not None and not include_observables:
            raise ValueError('Reward logging requires observables')
        self.reward_config = reward_config
        self.rewards = []
        self.observable_session = ObservableSession(
            catalogue, horizon=horizon, previous=previous_session, session_gap=session_gap,
            exposure_config=exposure_config
        ) if include_observables else None
        self.previous = None
        self.end_reason = None
        self.refresh()

    def refresh(self):
        short = self.stm.retrieval_state()
        long = self.ltm.retrieval_state()
        self.previous, self.current = getattr(self, 'current', None), self.retriever.retrieve_pools(
            short.interest_vector, long.interest_vector, short.watched_ids)
        if not any(self.current.availability_mask) and self.end_reason is None:
            self.end_reason = 'catalogue_exhausted'

    def state(self):
        short = self.stm.retrieval_state()
        long = self.ltm.retrieval_state()
        pools = tuple(pool.candidates for pool in self.current.pools)
        # All pools except Stable already report STM cosine. Score only Stable-only IDs.
        scores = {item.video_id: item.relevance for index in (0, 2, 3) for item in pools[index]}
        query = np.asarray(short.interest_vector)
        query = query / np.linalg.norm(query)
        for item in pools[1]:
            if item.video_id not in scores:
                embedding = self.catalogue.embeddings[self.catalogue.id_to_row[item.video_id]]
                scores[item.video_id] = float(np.clip(embedding @ query, -1, 1))
        public = self.observation
        return PolicyState(len(self.feedback) + 1, self.categories, tuple(self.feedback[-10:]),
                           short.watched_ids, short.interest_vector, long.interest_vector,
                           public.category_exposure if public else (),
                           public.affect_exposure if public else (), pools, tuple(scores.items()),
                           self.observable_session.snapshot(scores) if self.observable_session else None)

    def step_policy(self, policy):
        if self.end_reason:
            return None
        if self._simulator is None:
            raise ValueError('Automatic stepping requires a simulator session')
        state = self.state()
        decision = decide(policy, state)
        costs = selected_costs(state, decision.video_id) if self.reward_config is not None else None
        return state, decision, self._step(decision.video_id, costs)

    def step(self, video_id, *, ratio=None, liked=False, immediate_pass=False):
        if self.end_reason:
            raise ValueError('The session has ended')
        if video_id not in {item.video_id for pool in self.current.pools for item in pool.candidates}:
            raise ValueError('Choose an available candidate')
        costs = (self.observable_session.snapshot((video_id,)).candidates[0]
                 if self.reward_config is not None else None)
        return self._step(video_id, costs, ratio=ratio, liked=liked, immediate_pass=immediate_pass)

    def _step(self, video_id, costs, *, ratio=None, liked=False, immediate_pass=False):
        if self._simulator is not None:
            result = self._simulator.step(video_id)
            feedback = Feedback(video_id, result.watch_duration, result.watch_ratio,
                                result.completed, result.immediate_pass, getattr(result, 'liked', None))
            self.observation = result.observation
            if result.terminated or result.truncated:
                self.end_reason = result.truncation_reason or 'terminated'
        else:
            if (isinstance(ratio, bool) or not isinstance(ratio, Real) or not 0 <= ratio <= 1
                    or not isinstance(liked, bool) or not isinstance(immediate_pass, bool)):
                raise ValueError('Invalid manual feedback')
            immediate_pass = immediate_pass or ratio == 0
            ratio = 0.0 if immediate_pass else float(ratio)
            record = self.catalogue.records[self.catalogue.id_to_row[video_id]]
            feedback = Feedback(video_id, ratio * float(record.duration_seconds or 0), ratio,
                                ratio == 1, immediate_pass, liked and not immediate_pass)
        if costs is not None:
            self.rewards.append(calculate_reward(feedback, costs, self.reward_config))
        self.stm.update(video_id, feedback.watch_ratio, liked=bool(feedback.liked))
        weight = self.ltm.update(video_id, feedback.watch_ratio, liked=bool(feedback.liked),
                                 immediate_pass=feedback.immediate_pass)
        self.feedback.append(feedback)
        if self.observable_session is not None:
            self.observable_session.record(feedback)
        self.refresh()
        return feedback, weight
