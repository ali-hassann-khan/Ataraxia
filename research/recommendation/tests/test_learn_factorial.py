"""Factorial learning split, checkpoint and evaluation cache checks."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.recommendation.factorial import AXES
from research.recommendation.learn_experiment import checkpoint_train
from research.recommendation.learn_factorial import (
    split_configurations, training_plan, validation_specs, validate_shards, paired_runs,
)
from research.recommendation.learning import LinUCB


class FactorialLearningTests(unittest.TestCase):
    def test_configuration_partitions_are_disjoint_balanced_and_reproducible(self):
        splits = split_configurations()
        self.assertEqual(splits, split_configurations())
        self.assertEqual(list(map(len, splits.values())), [3072, 512, 512])
        self.assertEqual(len({row for rows in splits.values() for row in rows}), 4096)
        for rows in splits.values():
            for i, j in combinations(range(len(AXES)), 2):
                counts = Counter((row[i], row[j]) for row in rows)
                self.assertEqual(len(counts), 16)
                self.assertEqual(set(counts.values()), {len(rows) // 16})

    def test_training_prefix_and_separate_seed_domains(self):
        plans = [training_plan(run, 3072) for run in range(3)]
        sets = []
        for run, (indices, seeds) in enumerate(plans):
            self.assertEqual(set(indices), set(range(3072)))
            self.assertEqual(training_plan(run, 3072), (indices, seeds))
            self.assertEqual(len({row[0] for row in seeds}), 3072)
            self.assertEqual(len({row[1] for row in seeds}), 32)
            self.assertEqual(len({row[2] for row in seeds}), 32)
            sets.append(set().union(*map(set, zip(*seeds))))
        validation = {value for _, seeds in validation_specs(512, 3) for value in seeds}
        self.assertEqual(len(validation_specs(512, 3)), 1536)
        for left, right in combinations([*sets, validation], 2):
            self.assertFalse(left & right)

    def test_progressive_training_continues_after_freeze(self):
        seeds = [(i, 10, 20) for i in range(4)]
        seen = []

        def episode(agent, row):
            self.assertTrue(agent.training)
            seen.append(row)
            agent.b[0, 0] += 1
            return {'value': agent.b[0, 0].item()}

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            agent = LinUCB()
            checkpoint_train(folder, 'LinUCB', agent, seeds[:2], episode, 1)
            self.assertFalse(agent.training)
            result = checkpoint_train(folder, 'LinUCB', agent, seeds, episode, 1)
            self.assertEqual([row['value'] for row in result], [1., 2., 3., 4.])
            self.assertEqual(seen, seeds)

    def test_baseline_cache_reuses_fixed_subset_and_checks_identity(self):
        seen = []

        def episode(policy, seeds, config, write):
            seen.append(seeds)
            if write:
                write({'step': 1})
            return {'outcomes': {'completed': 1}}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            specs = validation_specs(2, 1)
            args = ([0, 1], 1, 'key', lambda _: {'Baseline': None}, episode)
            validate_shards(root, specs[:1], *args)
            full = validate_shards(root, specs, *args)
            self.assertEqual(seen, [specs[0][1], specs[1][1]])
            self.assertEqual(len(full['Baseline']), 2)
            with self.assertRaises(ValueError):
                validate_shards(root, specs, [0, 1], 1, 'wrong', lambda _: {'Baseline': None}, episode)

    def test_crossed_uncertainty_keeps_runs_and_profiles(self):
        from unittest.mock import patch
        seeds = [(i, 1, 2) for i in range(8)]
        control = {row: {'value': 0.} for row in seeds}
        a = {row: {'value': 1.} for row in seeds}
        b = {row: {'value': 2.} for row in seeds}
        with patch('research.recommendation.learn_factorial.metrics', side_effect=lambda row: row):
            summary = paired_runs([a, b], [control, control])['metrics']['value']
        self.assertEqual(summary['delta'], 1.5)
        self.assertEqual(summary['profile_ci95'], [1.5, 1.5])
        self.assertEqual(summary['crossed_ci95'], [1., 2.])
        self.assertGreater(summary['run_sd'], 0)
