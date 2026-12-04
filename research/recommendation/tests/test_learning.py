"""Deterministic learning, action masks, and checkpoint regression tests."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.learn_experiment import checkpoint_train, make_seeds
from research.recommendation.learning import (DQN, DQNConfig, LinUCB, LinUCBConfig, encode,
                                               masked_targets)
from research.recommendation.policy import decide
from research.recommendation.runner import InteractionRunner
from research.recommendation.tests.test_simulator import catalogue


class LearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        source = catalogue()
        retriever = FourPoolRetriever(source)
        initial = retriever.initialize_state(['Other'])
        self.state = InteractionRunner(source, retriever, initial.interest_vector, ('Other',)).state()
        self.data = encode(self.state)

    def test_shared_encoder_uses_fixed_mask_and_only_public_inputs(self):
        np.testing.assert_array_equal(self.data.mask, (True, True, False, False))
        np.testing.assert_array_equal(self.data.rows[2:], 0)
        np.testing.assert_array_equal(encode(self.state).rows, self.data.rows)
        self.assertTrue(np.isfinite(self.data.flatten()).all())
        with self.assertRaises(ValueError):
            encode(replace(self.state, observables=None))

    def test_linucb_selected_action_update_and_freeze(self):
        agent = LinUCB(LinUCBConfig(exploration=0.))
        before = agent.inverse.copy()
        agent.update(self.data, 1, .5)
        np.testing.assert_array_equal(before[[0, 2, 3]], agent.inverse[[0, 2, 3]])
        expected = np.linalg.inv(np.eye(len(agent.b[1])) + np.outer(self.data.rows[1], self.data.rows[1]))
        np.testing.assert_allclose(agent.inverse[1], expected, atol=1e-8)
        agent.freeze()
        self.assertEqual(decide(agent, self.state).action, 1)
        with self.assertRaises(RuntimeError):
            agent.update(self.data, 1, 1.)

    def test_terminal_masked_bootstrap(self):
        output = masked_targets(torch.tensor([1., 1., 1.]), torch.tensor([False, True, False]),
            torch.tensor([[False, True, False, False], [True]*4, [False]*4]),
            torch.tensor([[100., 4., 99., 100.]]*3), .5)
        torch.testing.assert_close(output, torch.tensor([3., 1., 1.]))

    def test_dqn_epsilon_freeze_target_sync_and_checkpoint_resume(self):
        config = DQNConfig(batch_size=2, target_interval=1, epsilon_start=1, epsilon_end=1)
        agent = DQN(config, 123)
        for _ in range(4):
            action = decide(agent, self.state).action
            self.assertIn(action, (0, 1))
            agent.update(self.data, action, .6, self.data)
        for a, b in zip(agent.target.parameters(), agent.online.parameters()):
            torch.testing.assert_close(a, b)
        data = BytesIO()
        torch.save(agent.checkpoint(), data)
        data.seek(0)
        restored = DQN(config, 123)
        restored.restore(torch.load(data, weights_only=True))
        for _ in range(3):
            chosen = decide(agent, self.state).action
            self.assertEqual(decide(restored, self.state).action, chosen)
            self.assertEqual(agent.update(self.data, chosen, .2), restored.update(self.data, chosen, .2))
        restored.freeze()
        with torch.no_grad():
            restored.online[-1].weight.zero_()
            restored.online[-1].bias.copy_(torch.tensor([0., 1., 200., 100.]))
        self.assertEqual(decide(restored, self.state).action, 1)
        before = restored.explore_rng.bit_generator.state
        self.assertEqual(restored.epsilon, 0)
        self.assertEqual(decide(restored, self.state), decide(restored, self.state))
        self.assertEqual(before, restored.explore_rng.bit_generator.state)
        self.assertIsNone(decide(restored, replace(self.state, pools=((),)*4)))
        with self.assertRaises(RuntimeError):
            restored.update(self.data, 0, .5)

    def test_seed_domains_and_configuration(self):
        training, testing = make_seeds(6, 4, 3)
        for index in range(3):
            self.assertFalse({row[index] for row in training} & {row[index] for row in testing})
        self.assertEqual((training, testing), make_seeds(6, 4, 3))
        for config in (lambda: LinUCBConfig(regularization=0),
                       lambda: DQNConfig(gamma=1.1), lambda: DQNConfig(replay_capacity=1)):
            with self.assertRaises(ValueError):
                config()


    def test_episode_checkpoint_resume_matches_uninterrupted(self):
        seeds = [(11, 12, 13), (21, 22, 23), (31, 32, 33)]
        config = DQNConfig(batch_size=1, target_interval=2)

        def run_episode(agent, seed):
            action = decide(agent, self.state).action
            return {'loss': agent.update(self.data, action, seed[0] / 100)}

        with TemporaryDirectory() as baseline, TemporaryDirectory() as resumed:
            uninterrupted, initial, continuation = (DQN(config, 1) for _ in range(3))
            expected = checkpoint_train(Path(baseline), 'DQN', uninterrupted, seeds, run_episode, 1)

            def interrupted(agent, seed):
                if seed == seeds[-1]:
                    raise RuntimeError('test interruption')
                return run_episode(agent, seed)

            with self.assertRaisesRegex(RuntimeError, 'test interruption'):
                checkpoint_train(Path(resumed), 'DQN', initial, seeds, interrupted, 1)
            actual = checkpoint_train(Path(resumed), 'DQN', continuation, seeds, run_episode, 1)
            self.assertEqual(expected, actual)
            self.assertFalse(continuation.training)
            for a, b in zip(uninterrupted.online.parameters(), continuation.online.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
