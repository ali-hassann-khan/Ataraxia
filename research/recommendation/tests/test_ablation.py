"""Phase 6 feature exclusion, masked sampling and archive-reuse checks."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.recommendation.ablation import AblatedLinUCB, FEATURES, MatchedMixture, REMOVED
from research.recommendation.ablation_artifacts import archived_evaluation, validate_outcome
from research.recommendation.ablation_experiment import (EvaluationJob, check_output, mixture_seed,
                                                         read_evaluation, shard_specs)
from research.recommendation.factorial import encoded
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.learning import EncodedState, LinUCB, LinUCBConfig, encode
from research.recommendation.policy import decide
from research.recommendation.runner import InteractionRunner
from research.recommendation.tests.test_simulator import catalogue


class AblationTests(unittest.TestCase):
    def setUp(self):
        source = catalogue()
        retriever = FourPoolRetriever(source)
        initial = retriever.initialize_state(['Other'])
        self.state = InteractionRunner(source, retriever, initial.interest_vector, ('Other',)).state()

    def test_active_feature_dimensions_and_retention(self):
        data = encode(self.state)
        expected = {'ContextFree': 1, 'NoFatigueRecovery': 29, 'NoBehaviour': 19, 'NoExposure': 24}
        for name, width in expected.items():
            with self.subTest(name=name):
                model = AblatedLinUCB(name, LinUCBConfig())
                self.assertEqual(model.b.shape, (4,width))
                self.assertEqual(model.inverse.shape, (4,width,width))
                self.assertEqual(set(FEATURES) - set(model.features), REMOVED[name])
                projected = model.project(data)
                np.testing.assert_array_equal(projected.mask, data.mask)
                np.testing.assert_array_equal(projected.rows, data.rows[:,model.indices])
        self.assertIn('recovery_suitability', AblatedLinUCB('NoFatigueRecovery',LinUCBConfig()).features)
        self.assertIn('fatigue', AblatedLinUCB('NoBehaviour',LinUCBConfig()).features)

    def test_context_free_is_exact_intercept_ucb_and_frozen(self):
        model = AblatedLinUCB('ContextFree',LinUCBConfig(.5,1))
        data = encode(self.state)
        for _ in range(4):
            model.update(data, 1, .4)
        self.assertAlmostEqual(model.inverse[1,0,0], .2)
        self.assertAlmostEqual(model.b[1,0], 1.6)
        model.freeze()
        self.assertEqual(decide(model,self.state).action,1)
        with self.assertRaises(RuntimeError):
            model.update(data,1,.4)

    def test_removed_inputs_cannot_change_projected_context_or_update(self):
        original = encode(self.state)
        for name in REMOVED:
            model = AblatedLinUCB(name, LinUCBConfig())
            altered = original.rows.copy()
            for feature in REMOVED[name]:
                altered[:,FEATURES.index(feature)] = 1e3
            equivalent = EncodedState(altered, original.mask)
            np.testing.assert_array_equal(model.project(original).rows, model.project(equivalent).rows)
            clone = AblatedLinUCB(name, LinUCBConfig())
            model.update(original,0,.25)
            clone.update(equivalent,0,.25)
            np.testing.assert_array_equal(model.b,clone.b)
            np.testing.assert_array_equal(model.inverse,clone.inverse)

    def test_legacy_selector_and_encoded_scores_agree(self):
        model = LinUCB()
        model.update(encode(self.state), 0, .3)
        self.assertEqual(model.select_pool(self.state),model.select_encoded(encode(self.state)))

    def test_mixture_masking_rng_and_zero_mass_fallback(self):
        target = (.1,.3,.2,.4)
        seed = mixture_seed(1,(700000,710000,720000))
        self.assertNotEqual(seed,mixture_seed(2,(700000,710000,720000)))
        model = MatchedMixture(target,seed)
        probabilities, fallback = model.probabilities((True, False, True, False))
        np.testing.assert_allclose(probabilities,(1/3,0,2/3,0))
        self.assertFalse(fallback)
        self.assertEqual(decide(model,self.state),decide(model,self.state))
        self.assertTrue(all(decide(model,replace(self.state,step=i)).action in (0,1) for i in range(1,40)))
        weights, fallback = MatchedMixture((0,0,1,0),seed).probabilities((True,True,False,False))
        self.assertTrue(fallback)
        np.testing.assert_array_equal(weights,(.5,.5,0,0))
        self.assertIsNone(decide(model,replace(self.state,pools=((),)*4)))

    def test_resume_refuses_changed_metadata_and_archive_rejects_missing_shard(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            first = check_output(path,{'test':1})
            self.assertEqual(first,check_output(path,{'test':1}))
            with self.assertRaisesRegex(ValueError,'manifest differs'):
                check_output(path,{'test':2})
            with self.assertRaisesRegex(ValueError,'Incomplete archived shards'):
                archived_evaluation(path, [(0,(1,2,3))], ('LinUCB',), {}, {})

    def test_reuse_validates_logged_reward_equation(self):
        reward = {'beta':.2,'lambda_sem':.2,'lambda_aff':.2}
        row = {'outcomes': {'impressions':30,'like_observations':30,'end_reason':'horizon',
                            'likes':3,'mean_watch_ratio':.5,'reward':{
                                'missing_likes':0,'interactions':30,
                                'engagement_reward':{'mean':.42},'semantic_cost':{'mean':.4},
                                'affective_cost':{'mean':.5},'scalar_reward':{'mean':.24}}},
               'action_counts':{'Current':30}, 'measured_exposure':{'hybrid':(.4,.5)}}
        validate_outcome(row,reward)
        row['outcomes']['reward']['scalar_reward']['mean'] = .23
        with self.assertRaisesRegex(ValueError,'reward mismatch'):
            validate_outcome(row,reward)


    def test_parallel_shards_preserve_group_ids_seed_order_and_resume_keys(self):
        specs = tuple((i, (i, env, env+3)) for i in range(512) for env in range(3))
        groups = shard_specs(specs)
        self.assertEqual(tuple(groups), tuple(range(32)))
        self.assertTrue(all(len(rows)==48 for rows in groups.values()))
        self.assertEqual(tuple(row for batch in groups.values() for row in batch), specs)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            tiny_specs = groups[0][:1] + groups[1][:1]
            key = {'manifest': 'example', 'checkpoint': 'frozen'}
            job = EvaluationJob(path, 1, 'NoExposure', tiny_specs, None, key)
            with self.assertRaisesRegex(ValueError, 'did not publish'):
                read_evaluation(job, [])
            for group, rows in reversed(tuple(shard_specs(tiny_specs).items())):
                (path/f'shard-{group:03}.json').write_text(encoded({
                    'key': {'key': key, 'specs': rows},
                    'episodes': [{'policy': job.name, 'seeds': seed, 'value': index} for index, seed in rows],
                }))
            result = read_evaluation(job, [])
            self.assertEqual(list(result), [seed for _, seed in tiny_specs])
            self.assertEqual(list(result.values()), [{'value':0}, {'value':16}])
            with self.assertRaisesRegex(ValueError, 'Invalid cached evaluation shard'):
                read_evaluation(replace(job, key={'manifest':'changed'}), [])
