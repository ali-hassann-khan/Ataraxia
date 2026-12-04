from dataclasses import replace
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from backend.recommendation import policy as serving
from research.recommendation.ablation import AblatedLinUCB
from research.recommendation.learning import LinUCBConfig, encode
from research.recommendation.policy import decide
from research.recommendation.tests.test_simulator import catalogue


class ServingParity(TestCase):
    def setUp(self):
        self.freeze = json.loads(serving.FREEZE.read_text())
        self.path = serving.ROOT / self.freeze['checkpoints']['NoBehaviour']['1']['path']
        self.policy = serving.FrozenPolicy(self.freeze, self.path)
        self.reference = AblatedLinUCB('NoBehaviour', LinUCBConfig(**self.freeze['linucb']))
        self.reference.restore(torch.load(self.path, weights_only=True)['learner'])
        self.reference.freeze()
        source = catalogue()
        resources = serving.PolicyResources(source, serving.FourPoolRetriever(source), self.policy,
                                           serving.ExposureConfig(**self.freeze['exposures']['hybrid']))
        self.session = resources.session(['Other'], SimpleNamespace(category_exposure=(('Other', 0.),),
                                                                   affect_exposure=(0.,)*11))

    def test_decisions_and_scores_before_and_after_feedback(self):
        for ratio in (.75, 0):
            state = self.session.state()
            expected = self.reference.project(encode(state))
            np.testing.assert_array_equal(self.policy.features(state).rows, expected.rows)
            values = np.einsum('ai,aij,aj->a', expected.rows, self.reference.inverse, self.reference.b)
            actual = self.policy.recommend(state)
            decision = decide(self.reference, state)
            self.assertEqual((actual.action, actual.video_id), (decision.action, decision.video_id))
            self.assertEqual(actual.scores, tuple(v if ok else None for v, ok in zip(values, expected.mask)))
            self.session.step(actual.video_id, ratio=ratio)

    def test_empty_ties_and_invalid(self):
        state = self.session.state()
        self.assertIsNone(self.policy.recommend(replace(state, pools=((),)*4)))
        with patch('backend.recommendation.policy.np.einsum', return_value=np.zeros(4)):
            self.assertEqual(self.policy.recommend(state).action, 0)
        with self.assertRaises(ValueError):
            self.policy.recommend(replace(state, stm_vector=np.full_like(state.stm_vector, np.nan)))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            serving.FrozenPolicy(self.freeze, serving.FREEZE)
        with self.assertRaises(FileNotFoundError):
            serving.FrozenPolicy(self.freeze, self.path.with_suffix('.missing'))

    def test_worker_cache_validates_once_and_rejects_mismatch(self):
        source = self.session.catalogue
        serving._resources.cache_clear()
        self.addCleanup(serving._resources.cache_clear)
        with patch.object(serving, 'load_local_database', return_value=source) as loader:
            with self.assertRaisesRegex(ValueError, 'catalogue fingerprint'):
                serving.worker_resources()
            with patch.object(serving, 'catalogue_hash', return_value=self.freeze['catalogue']):
                first = serving.worker_resources()
                self.assertIs(first, serving.worker_resources())
            self.assertEqual(loader.call_count, 2)
