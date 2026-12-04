"""Factorial design checks using initialization and stubbed outcomes only."""
from dataclasses import asdict
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.recommendation.evaluate import CONFIG, run
from research.recommendation.factorial import arm_factory, configuration, execute, freeze, plan, publish
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.policy import Feedback, decide
from research.recommendation.runner import InteractionRunner
from research.recommendation.simulator import SyntheticSimulator
from research.recommendation.simulator.response import completion_probability, like_probability, start_probability
from research.recommendation.tests.test_simulator import catalogue


class FactorialTests(unittest.TestCase):
    def test_complete_frozen_assignment_and_split_isolation(self):
        dev, final = plan('development'), plan('final')
        for design in (dev, final):
            self.assertEqual(len(design['assignments']), 4096)
            self.assertEqual(set(design['assignments'].values()), set(product(range(4), repeat=6)))
            self.assertEqual(design, plan(design['split']))
        for key in ('assignments', 'environment', 'quality'):
            self.assertFalse(set(dev[key]) & set(final[key]))
        self.assertNotEqual(list(dev['assignments'].values()), list(final['assignments'].values()))
        seeds = []
        for design in (dev, final):
            factory = arm_factory(design)
            seeds.append({factory(int(profile), env)['Uniform'].seed
                          for profile, env in product(design['assignments'], design['environment'])})
        self.assertFalse(seeds[0] & seeds[1])
        self.assertEqual(list(map(len, seeds)), [12288, 24576])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze(root)
            original = (root / 'design.json').read_bytes()
            freeze(root)
            self.assertEqual(original, (root / 'design.json').read_bytes())

    def test_matched_initialization_and_public_state(self):
        design = plan('development')
        profile = next(iter(design['assignments']))
        source = catalogue()
        retriever = FourPoolRetriever(source)
        a = SyntheticSimulator(source, CONFIG)
        b = SyntheticSimulator(source, configuration(design['assignments'][profile]))
        seeds = int(profile), design['environment'][0]
        public = a.reset(*seeds, quality_seed=design['quality'][0])
        self.assertEqual(public, b.reset(*seeds, quality_seed=design['quality'][0]))
        np.testing.assert_array_equal(a._interest, b._interest)
        self.assertEqual(a._quality, b._quality)
        for channel in (1, 2, 3, 4):
            self.assertEqual(a._channel(channel, 1).random(), b._channel(channel, 1).random())
        state = InteractionRunner(source, retriever, public.onboarding_vector, public.categories,
                                  observation=public).state()
        self.assertEqual(set(asdict(state)), {'step', 'categories', 'recent_feedback', 'served_ids',
                                              'stm_vector', 'ltm_vector', 'category_exposure',
                                              'affect_exposure', 'pools', 'union_stm_scores', 'observables'})
        serialized_keys = json.dumps(asdict(state))
        for private in ('start_intercept', 'repetition_weight', 'propensity', 'quality_seed',
                        'completion_probability', 'latent'):
            self.assertNotIn(private, serialized_keys)

    def test_probability_bounds_and_saturation(self):
        # Stress grid, not a distribution of observed impressions.
        low_engagement = []
        for levels in product(range(4), repeat=6):
            config = configuration(levels)
            p = start_probability(2, 1, config)
            low_engagement.append(p)
            for value in (p, start_probability(0, 0, config),
                          completion_probability(-1, -1, 1, config),
                          completion_probability(1, 1, 0, config),
                          like_probability(-1, 0, 0, config.like),
                          like_probability(1, 1, 0, config.like)):
                self.assertTrue(0 < value < 1)
        # The unit-distance/exposure bounds admit rare rates below 1%.
        self.assertLess(min(low_engagement), .01)
        self.assertGreater(min(low_engagement), .003)

    def test_compact_and_full_statistics_with_stubbed_rollout(self):
        source = catalogue()
        plan_seeds = ((100000, 100001), (110000,), (120000,))
        retriever = FourPoolRetriever(source)
        state = InteractionRunner(source, retriever, retriever.initialize_state(['Other']).interest_vector,
                                  ('Other',)).state()

        def stub(catalogue, retriever, policy, seeds, *, config, log):
            decision = decide(policy, state)
            if log:
                public = SyntheticSimulator(source, config).reset(*seeds[:2], quality_seed=seeds[2])
                log(state, decision, Feedback(decision.video_id, 0, 0, False, True, False), 0, public)
            return dict(impressions=1, mean_watch_ratio=0, watch_seconds=0, completions=0,
                        passes=1, likes=0, like_observations=1, distinct_categories=1,
                        adjacent_category_repeats=0, adjacent_pairs=0,
                        mean_item_recovery_annotation=.5, fallbacks=0)

        compact, full = [], []
        with (patch('research.recommendation.evaluate.rollout', side_effect=stub),
              redirect_stdout(StringIO())):
            run(source, 'development', compact.append, seed_plan=plan_seeds, detailed=lambda _: False)
            run(source, 'development', full.append, seed_plan=plan_seeds)
        self.assertEqual(compact, [row for row in full if row['type'] != 'decision'])
        self.assertTrue(any(row['type'] == 'decision' for row in full))

    def test_checkpoint_is_atomic_and_non_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'batch.jsonl'
            def fail(write):
                write({'partial': True})
                raise RuntimeError('interrupted')
            with self.assertRaises(RuntimeError):
                publish(path, fail)
            self.assertFalse(path.exists())
            publish(path, lambda write: write({'complete': True}))
            with self.assertRaises(FileExistsError):
                publish(path, lambda write: write({'complete': False}))
            self.assertEqual(json.loads(path.read_text()), {'complete': True})


    def test_disjoint_batches_resume_and_match_serial_order(self):
        design = plan('development')
        source = catalogue()

        def fake_run(catalogue, split, write, *, seed_plan, **kwargs):
            write({'type': 'fixture', 'profiles': seed_plan[0]})

        with (tempfile.TemporaryDirectory() as directory,
              patch('research.recommendation.factorial.load_local_database', return_value=source),
              patch('research.recommendation.factorial.run', side_effect=fake_run) as mock,
              redirect_stdout(StringIO())):
            root = Path(directory)
            serial, reordered = root / 'serial', root / 'reordered'
            execute(serial, design, 'heterogeneous', 0, 2, False)
            execute(reordered, design, 'heterogeneous', 1, 2, False)
            execute(reordered, design, 'heterogeneous', 0, 2, False)
            self.assertEqual(mock.call_count, 4)
            for name in ('batch-000.jsonl', 'batch-001.jsonl'):
                suffix = Path('development/heterogeneous') / name
                self.assertEqual((serial / suffix).read_bytes(), (reordered / suffix).read_bytes())
