"""Stage 5B policy boundary, replay and fair comparison checks."""
from dataclasses import FrozenInstanceError, asdict, replace
import json
import unittest

from research.recommendation.evaluate import compare_snapshot, policies, replay_snapshot, rollout
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.policy import FixedPool, PolicyState, RelevanceOnly, UniformAvailable, decide
from research.recommendation.runner import InteractionRunner
from research.recommendation.simulator import LikeConfig, SimulatorConfig, SyntheticSimulator
from research.recommendation.tests.test_simulator import catalogue


class PolicyEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.catalogue = catalogue()
        self.retriever = FourPoolRetriever(self.catalogue)
        self.config = SimulatorConfig(start_intercept=-1000, like=LikeConfig())
        self.game = SyntheticSimulator(self.catalogue, self.config)
        self.public = self.game.reset(42, 73, quality_seed=90)
        self.runner = InteractionRunner(
            self.catalogue, self.retriever, self.public.onboarding_vector, self.public.categories,
            simulator=self.game, observation=self.public)

    def test_public_state_round_trip_and_allowlist(self):
        state = self.runner.state()
        row = json.loads(json.dumps({'state': asdict(state)}))
        self.assertEqual(PolicyState.from_dict(row['state']), state)
        self.assertEqual(replay_snapshot(row, policies(42, 73)),
                         compare_snapshot(state, policies(42, 73)))
        self.assertEqual(set(row['state']), {
            'step', 'categories', 'recent_feedback', 'served_ids', 'stm_vector', 'ltm_vector',
            'category_exposure', 'affect_exposure', 'pools', 'union_stm_scores', 'observables'})
        self.assertEqual(state.category_exposure, self.public.category_exposure)
        self.assertEqual(state.affect_exposure, self.public.affect_exposure)
        with self.assertRaises(FrozenInstanceError):
            state.step = 99

    def test_action_masks_fallback_overlap_and_exhaustion(self):
        state = self.runner.state()
        self.assertEqual(state.availability, (True, True, False, False))
        current, stable = decide(FixedPool(0), state), decide(FixedPool(1), state)
        self.assertEqual(current.video_id, stable.video_id)
        self.assertNotEqual(current.action, stable.action)
        self.assertEqual(len(state.candidate_union[current.video_id]), 2)
        self.assertEqual(decide(FixedPool(3), state), current)

        class Invalid:
            def select_pool(self, state):
                return 3

        class BadVideo:
            def select_video(self, state):
                return 'outside'

        with self.assertRaises(ValueError):
            decide(Invalid(), state)
        with self.assertRaises(ValueError):
            decide(BadVideo(), state)
        self.assertIsNone(decide(Invalid(), replace(state, pools=((), (), (), ()))))

    def test_union_relevance_ties_and_uniform_order_independence(self):
        state = self.runner.state()
        state = replace(state, union_stm_scores=(('B', .5), ('A', .5)))
        self.assertEqual(decide(RelevanceOnly(), state).video_id, 'A')
        selected = decide(UniformAvailable(123), state)
        decide(UniformAvailable(123), replace(state, step=70))
        self.assertEqual(decide(UniformAvailable(123), state), selected)
        self.assertIn(selected.action, (0, 1))

    def test_pass_updates_once_and_blocks_repeat_then_terminates(self):
        initial = self.runner.state()
        _, decision, (feedback, weight) = self.runner.step_policy(FixedPool(0))
        state = self.runner.state()
        self.assertTrue(feedback.immediate_pass)
        self.assertIs(feedback.liked, False)
        self.assertEqual(weight, 0)
        self.assertEqual(state.stm_vector, initial.stm_vector)
        self.assertEqual(state.ltm_vector, initial.ltm_vector)
        self.assertEqual(state.served_ids, (decision.video_id,))
        self.assertEqual(state.recent_feedback, (feedback,))
        self.assertNotIn(decision.video_id, state.candidate_union)
        with self.assertRaises(ValueError):
            self.runner.step(decision.video_id)
        self.assertEqual(self.runner.state(), state)
        self.runner.step_policy(FixedPool(0))
        self.assertEqual(self.runner.end_reason, 'catalogue_exhausted')
        self.assertIsNone(self.runner.step_policy(FixedPool(0)))
        self.assertEqual(len(self.runner.feedback), 2)

    def test_horizon_and_like_disabled_outcome(self):
        logged = []
        config = SimulatorConfig(horizon=1)
        result = rollout(self.catalogue, self.retriever, FixedPool(0), (42, 73, 90),
                         config=config, log=lambda *row: logged.append(row))
        self.assertEqual(result['end_reason'], 'horizon')
        self.assertEqual(result['impressions'], 1)
        self.assertEqual(result['like_observations'], 0)
        self.assertIsNone(logged[0][2].liked)

    def test_paired_seed_replay_is_exact_and_policy_order_independent(self):
        def run(names):
            arms = policies(42, 73)
            result = {}
            for name in names:
                trace = []
                outcomes = rollout(self.catalogue, self.retriever, arms[name], (42, 73, 90),
                                   log=lambda *row: trace.append(row))
                result[name] = (trace, outcomes)
            return result

        names = list(policies(42, 73))
        forward = run(names)
        self.assertEqual(forward, run(reversed(names)))
        initial_states = [trace[0][0] for trace, _ in forward.values()]
        self.assertTrue(all(state == initial_states[0] for state in initial_states))
