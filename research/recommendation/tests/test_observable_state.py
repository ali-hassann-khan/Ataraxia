"""Phase 1 adapter checks against the unchanged backend calculations."""
from dataclasses import asdict, replace
from datetime import timedelta
import json
import unittest

from backend.user_state.fatigue import calculate_carryover, calculate_fatigue
from backend.user_state.interaction_history import aggregate_interaction_history
from research.recommendation.evaluate import policies, rollout
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.observable_state import EPOCH, ObservableSession
from research.recommendation.policy import Feedback, PolicyState
from research.recommendation.runner import InteractionRunner
from research.recommendation.tests.test_simulator import catalogue


class ObservableStateTests(unittest.TestCase):
    def setUp(self):
        self.catalogue = catalogue()

    def test_cold_start_and_missing_feedback(self):
        session = ObservableSession(self.catalogue, horizon=30)
        cold = session.snapshot(['B'])
        self.assertEqual((cold.fatigue_risk, cold.recovery_need, cold.session_progress), (0, 0, 0))
        self.assertIsNone(cold.recent_mean_watch_ratio)
        self.assertIsNone(cold.recent_like_rate)
        self.assertEqual(cold.candidates[0].semantic_saturation, 0)
        session.record(Feedback('A', None, None, False, False, None))
        state = session.snapshot(['B'])
        self.assertIsNone(state.recent_mean_watch_ratio)
        self.assertIsNone(state.recent_like_rate)
        self.assertNotIn('session_watch_ms', state.available_features)
        self.assertEqual(session.user_state()['recent_departures'], ['unknown'])

    def test_impression_history_milliseconds_windows_and_trend(self):
        session = ObservableSession(self.catalogue, horizon=10)
        for _ in range(5):
            session.record(Feedback('A', 70.123, 1, True, False, None))
        for ratio in (.75, .8, .25, 0., 0.):
            session.record(Feedback('B', 20 * ratio, ratio, False, ratio == 0, ratio == .8))
        state = session.snapshot(['B', 'A'])
        self.assertEqual(session.now, EPOCH + timedelta(milliseconds=session.watch_ms, seconds=10))
        aggregated = aggregate_interaction_history(session.events, session.watch_ms, session.now)
        self.assertEqual(aggregated['recent_departures'], ['mid', 'late', 'mid', 'early', 'early'])
        self.assertEqual(len(aggregated['watch_exposures']), 8)
        self.assertEqual(state.session_watch_ms, 386615)
        self.assertLess(state.recent_watch_ms, state.session_watch_ms)
        self.assertAlmostEqual(state.watch_ratio_trend, -.64)
        self.assertEqual((state.recent_like_rate, state.observable_likes, state.consecutive_passes), (.2, 5, 2))
        self.assertEqual((state.recent_pass_rate, state.recent_completion_rate, state.session_progress), (.2, .5, 1))
        self.assertEqual(tuple(c.video_id for c in state.candidates), ('B', 'A'))
        self.assertEqual(state.recovery_need, state.fatigue_risk)
        for candidate in state.candidates:
            for value in (candidate.semantic_saturation, candidate.affective_saturation, candidate.recovery_bonus):
                self.assertTrue(0 <= value <= 1)
        self.assertGreater(state.candidates[0].affective_saturation, 0)
        self.assertGreater(state.candidates[1].semantic_saturation, state.candidates[0].semantic_saturation)

    def test_session_carryover_and_decay_without_old_exposures(self):
        first = ObservableSession(self.catalogue)
        first.record(Feedback('A', 60, 1, True, False, False))
        previous = first.carryover()
        second = ObservableSession(self.catalogue, previous=previous, session_gap=timedelta(minutes=30))
        before = second.snapshot(['A'])
        carry = calculate_carryover(previous.fatigue_risk, timedelta(minutes=30))
        self.assertEqual(before.carryover_fatigue, carry)
        self.assertEqual(before.fatigue_risk, calculate_fatigue(0, carry))
        self.assertEqual(before.session_watch_ms, 0)
        self.assertEqual(before.candidates[0].affective_saturation, 0)
        second.record(Feedback('B', 0, 0, False, True, None))
        self.assertEqual(second.snapshot(['A']).carryover_fatigue,
                         calculate_carryover(previous.fatigue_risk, timedelta(minutes=30, seconds=1)))

    def test_snapshot_replay_candidate_alignment_and_no_private_fields(self):
        retriever = FourPoolRetriever(self.catalogue)
        initial = retriever.initialize_state(['Other'])
        runner = InteractionRunner(self.catalogue, retriever, initial.interest_vector, ('Other',))
        state = runner.state()
        self.assertEqual(state, runner.state())
        data = json.loads(json.dumps(asdict(state)))
        self.assertEqual(state, PolicyState.from_dict(data))
        self.assertEqual([row.video_id for row in state.observables.candidates], list(dict(state.union_stm_scores)))
        self.assertEqual(set(data['observables']), set(asdict(state.observables)))
        self.assertEqual(set(data['observables']['candidates'][0]),
                         {'video_id', 'semantic_saturation', 'affective_saturation', 'recovery_bonus'})
        for private in ('latent', 'future', 'propensity', 'quality', 'probability', 'ended_at', 'occurred_at'):
            self.assertNotIn(private, json.dumps(data))
        self.assertIsNone(PolicyState.from_dict({k: v for k, v in data.items() if k != 'observables'}).observables)

    def test_existing_arms_match_when_features_are_unused(self):
        retriever = FourPoolRetriever(self.catalogue)
        for policy in policies(42, 73).values():
            traces = []
            for enabled in (False, True):
                rows = []
                outcome = rollout(self.catalogue, retriever, policy, (42, 73, 90),
                                  include_observables=enabled, log=lambda *row: rows.append(row))
                traces.append((outcome, [(replace(row[0], observables=None), *row[1:]) for row in rows]))
            self.assertEqual(*traces)
