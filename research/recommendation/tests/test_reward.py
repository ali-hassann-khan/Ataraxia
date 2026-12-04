"""Reward contracts and temporal alignment in the shared research loop."""
from dataclasses import asdict, replace
import json
import math
import unittest

from research.recommendation.evaluate import rollout, run
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.observable_state import CandidateObservables
from research.recommendation.policy import Feedback, FixedPool
from research.recommendation.reward import RewardConfig, calculate_reward, selected_costs
from research.recommendation.runner import InteractionRunner
from research.recommendation.simulator import SimulatorConfig
from research.recommendation.tests.test_simulator import catalogue


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.feedback = Feedback('A', 5, .5, False, False, True)
        self.costs = CandidateObservables('A', .4, .6, .9)

    def test_equation_missing_like_and_zero_penalties(self):
        settings = RewardConfig(.25, .5, .25)
        result = calculate_reward(self.feedback, self.costs, settings)
        self.assertEqual(result.engagement_reward, .625)
        self.assertAlmostEqual(result.scalar_reward, .275)
        self.assertEqual((result.semantic_cost, result.affective_cost), (.4, .6))
        self.assertFalse(result.like_missing)
        missing = calculate_reward(replace(self.feedback, liked=None), self.costs, settings)
        unlike = calculate_reward(replace(self.feedback, liked=False), self.costs, settings)
        self.assertTrue(missing.like_missing)
        self.assertFalse(unlike.like_missing)
        self.assertEqual(missing.engagement_reward, .5)
        self.assertEqual(unlike.engagement_reward, .375)
        zero = calculate_reward(self.feedback, self.costs, RewardConfig(.25))
        self.assertEqual(zero.engagement_reward, zero.scalar_reward)
        changed = replace(self.feedback, completed=True, immediate_pass=True)
        self.assertEqual(result, calculate_reward(changed, replace(self.costs, recovery_bonus=0), settings))

    def test_bounds_and_validation(self):
        settings = RewardConfig(.25, 2, 3)
        for q in (0, 1):
            for liked in (False, True, None):
                for cost in (0, 1):
                    result = calculate_reward(replace(self.feedback, watch_ratio=q, liked=liked),
                                              CandidateObservables('A', cost, cost, 0), settings)
                    self.assertTrue(0 <= result.engagement_reward <= 1)
                    self.assertTrue(-5 <= result.scalar_reward <= 1)
        self.assertEqual(calculate_reward(replace(self.feedback, liked=False), self.costs,
                                          RewardConfig(beta=1)).engagement_reward, 0)
        for params in ({'beta': 1.01}, {'beta': -.1}, {'beta': True},
                       {'lambda_sem': -1}, {'lambda_aff': math.inf},
                       {'lambda_sem': 1e308, 'lambda_aff': 1e308}, {'beta': math.nan}):
            with self.assertRaises(ValueError):
                RewardConfig(**params)
        for feedback, costs in ((replace(self.feedback, video_id='B'), self.costs),
                                (replace(self.feedback, watch_ratio=1.01), self.costs),
                                (replace(self.feedback, liked=1), self.costs),
                                (self.feedback, replace(self.costs, semantic_saturation=math.nan))):
            with self.assertRaises(ValueError):
                calculate_reward(feedback, costs)

    def test_runner_uses_selected_pre_decision_costs_and_post_decision_feedback(self):
        source = catalogue()
        retriever = FourPoolRetriever(source)
        starting = retriever.initialize_state(['Other'])
        settings = RewardConfig(.25, 1, 1)
        runner = InteractionRunner(source, retriever, starting.interest_vector, ('Other',),
                                   reward_config=settings)
        self.assertEqual(runner.rewards, [])
        with self.assertRaises(ValueError):
            selected_costs(runner.state(), 'unknown')
        runner.step('A', ratio=1)
        pre = runner.state()
        self.assertEqual(pre.served_ids, ('A',))
        self.assertNotIn('scalar_reward', json.dumps(asdict(pre)))
        costs = selected_costs(pre, 'B')
        feedback, _ = runner.step('B', ratio=.5, liked=True)
        self.assertEqual(len(runner.rewards), 2)
        self.assertEqual(runner.rewards[-1], calculate_reward(feedback, costs, settings))
        self.assertNotEqual(costs, runner.observable_session.snapshot(('B',)).candidates[0])
        with self.assertRaises(ValueError):
            InteractionRunner(source, retriever, starting.interest_vector, ('Other',),
                              include_observables=False, reward_config=settings)

    def test_rollout_logs_are_deterministic_and_do_not_change_outcomes(self):
        source = catalogue()
        retriever = FourPoolRetriever(source)
        options = dict(config=SimulatorConfig(), reward_config=RewardConfig(.25, .2, .3))
        enabled, repeated, baseline = [], [], []
        policy = FixedPool(0)
        first = rollout(source, retriever, policy, (42, 73, 90), **options, log=lambda *row: enabled.append(row))
        self.assertEqual(first, rollout(source, retriever, policy, (42, 73, 90), **options,
                                        log=lambda *row: repeated.append(row)))
        self.assertEqual(enabled, repeated)
        self.assertEqual({key: value for key, value in first.items() if key != 'reward'},
                         rollout(source, retriever, policy, (42, 73, 90), config=options['config'],
                                 log=lambda *row: baseline.append(row)))
        self.assertEqual([row[:5] for row in enabled], baseline)
        self.assertEqual(first['reward']['missing_likes'], first['impressions'])

    def test_structured_logs_keep_reward_components_with_or_without_snapshots(self):
        source = catalogue()
        kwargs = dict(seed_plan=((42,), (73,), (90,)), summarize=False,
                      reward_config=RewardConfig(.25, .2, .3))
        compact, full = [], []
        run(source, 'development', full.append, **kwargs)
        run(source, 'development', compact.append, detailed=lambda _: False, **kwargs)
        self.assertEqual(compact, [row for row in full if row['type'] != 'decision'])
        decisions = [row for row in full if row['type'] == 'decision']
        self.assertTrue(decisions)
        self.assertEqual(set(decisions[0]['reward']),
                         {'engagement_reward', 'semantic_cost', 'affective_cost', 'scalar_reward', 'like_missing'})
        self.assertTrue(all('reward' in row['outcomes'] for row in compact if row['type'] == 'episode'))
