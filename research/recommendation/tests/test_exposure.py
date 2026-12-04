"""Mathematical and compatibility checks for the optional exposure formulation."""
from dataclasses import replace
import math
import unittest

import numpy as np

from research.recommendation.evaluate import rollout
from research.recommendation.exposure import ExposureConfig, js_distance, normalized_exposure
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.observable_state import ObservableSession
from research.recommendation.policy import Feedback, FixedPool
from research.recommendation.reward import RewardConfig
from research.recommendation.tests.test_simulator import catalogue


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.catalogue = catalogue()
        first, second = self.catalogue.records
        self.catalogue = replace(self.catalogue, records=(
            replace(first, valence=-1, arousal=0, emotions=(1., 0., 0., 0., 0., 0., 0., 0.)),
            replace(second, valence=1, arousal=1, emotions=(0., 1., 0., 0., 0., 0., 0., 0.)),
        ))

    def test_base2_js_distance(self):
        p, q = np.array((1., 0.)), np.array((0., 1.))
        self.assertEqual(js_distance(p, p), 0)
        self.assertEqual(js_distance(p, q), 1)
        self.assertAlmostEqual(js_distance(p, (p + q) / 2), .5579230452841438)
        self.assertEqual(js_distance(p, q), js_distance(q, p))

    def test_normalized_repeat_diverse_and_empty(self):
        for alpha in (0, .5, 1):
            cfg = ExposureConfig('normalized', 10, .2, alpha)
            self.assertEqual(list(normalized_exposure(self.catalogue, ['A'], [], cfg)), [(0, 0)])
            self.assertEqual(list(normalized_exposure(self.catalogue, ['A'], ['A'] * 5, cfg)), [(1, 1)])
            expected = 1 / (1 + math.exp(-.2))
            semantic, affective = next(normalized_exposure(self.catalogue, ['A'], ['B', 'A'], cfg))
            self.assertAlmostEqual(semantic, expected)
            self.assertAlmostEqual(affective, expected)

    def test_pass_in_window_and_alpha_interpolation(self):
        first, second = self.catalogue.records
        similar_emotion = replace(second, emotions=first.emotions)
        source = replace(self.catalogue, records=(first, similar_emotion))
        outputs = []
        for alpha in (0, .5, 1):
            session = ObservableSession(source, exposure_config=ExposureConfig('normalized', 1, .2, alpha))
            session.record(Feedback('A', 10, 1, True, False, False))
            session.record(Feedback('B', 0, 0, False, True, None))
            state = session.snapshot(['A'])
            self.assertEqual(state.session_watch_ms, 10000)
            self.assertEqual(state.candidates[0].semantic_saturation, 0)
            outputs.append(state.candidates[0].affective_saturation)
        self.assertEqual(outputs, [0, .5, 1])

    def test_missing_and_invalid_annotations_and_extreme_decay(self):
        first, second = self.catalogue.records
        source = replace(self.catalogue, records=(first, replace(second, emotions=None)))
        cfg = ExposureConfig('normalized', 5, 1e308)
        self.assertEqual(next(normalized_exposure(source, ['A'], ['A', 'B', 'B'], cfg)), (0, 1))
        self.assertEqual(next(normalized_exposure(source, ['A'], ['B'], cfg)), (0, 0))
        with self.assertRaisesRegex(ValueError, 'candidate'):
            list(normalized_exposure(source, ['B'], ['A'], cfg))
        for kwargs in ({'k': 0}, {'k': True}, {'alpha': 1.1}, {'gamma': math.inf}, {'gamma': -1}):
            with self.assertRaises(ValueError):
                ExposureConfig(**kwargs)

    def test_rollout_keeps_decisions_and_feedback(self):
        retriever = FourPoolRetriever(self.catalogue)
        outcomes, traces = [], []
        for formulation in ('backend', 'normalized'):
            rows = []
            results = rollout(self.catalogue, retriever, FixedPool(0), (42, 73, 90),
                              exposure_config=ExposureConfig(formulation), reward_config=RewardConfig(.2, .1, .1),
                              log=lambda *row: rows.append(row))
            outcomes.append({key: value for key, value in results.items() if key != 'reward'})
            traces.append([row[1:5] for row in rows])
        self.assertEqual(*outcomes)
        self.assertEqual(*traces)
