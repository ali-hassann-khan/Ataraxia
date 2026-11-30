"""Adaptive policy ranking, rule paths, and paired exposure instrumentation."""
from dataclasses import replace
import unittest

from research.recommendation.adaptive import AdaptiveThresholds, DiversityGreedy, RuleAdaptive
from research.recommendation.adaptive_demo import episode
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.observable_state import CandidateObservables
from research.recommendation.policy import FixedPool, decide
from research.recommendation.runner import InteractionRunner
from research.recommendation.simulator import SimulatorConfig
from research.recommendation.tests.test_retrieval import catalogue, unit


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.catalogue = catalogue()
        self.retriever = FourPoolRetriever(self.catalogue)
        state = InteractionRunner(self.catalogue, self.retriever, unit(), ('Main',)).state()
        def candidate(vid):
            return replace(state.pools[0][0], video_id=vid)
        # Stable carries an irrelevant native pool score to catch incorrect score mixing.
        self.state = replace(state, pools=tuple((candidate(vid),) for vid in 'ABCD'),
                             union_stm_scores=(('A', .9), ('B', .82), ('C', .8), ('D', .77)),
                             observables=replace(state.observables, candidates=(
                                 CandidateObservables('A', .8, .85, 0),
                                 CandidateObservables('B', .2, .8, 0),
                                 CandidateObservables('C', .3, .5, 0),
                                 CandidateObservables('D', .1, .1, 0))))

    def test_greedy_formula_common_relevance_and_masks(self):
        self.assertEqual(decide(DiversityGreedy(0, 0), self.state).video_id, 'A')
        self.assertEqual(decide(DiversityGreedy(.2, 0), self.state).video_id, 'B')
        self.assertEqual(decide(DiversityGreedy(.2, .2), self.state).video_id, 'D')
        masked = replace(self.state, pools=(*self.state.pools[:3], ()))
        self.assertEqual(decide(DiversityGreedy(.2, .2), masked).video_id, 'C')
        self.assertIsNone(decide(DiversityGreedy(), replace(self.state, pools=((),)*4)))

    def test_ties_break_by_canonical_id_then_action(self):
        state = replace(self.state, pools=(self.state.pools[1], self.state.pools[0],
                                           self.state.pools[0], ()),
                        union_stm_scores=(('A', .9), ('B', .9)))
        self.assertEqual(decide(DiversityGreedy(0, 0), state).action, 1)

    def test_rules_cold_recovery_diversity_and_fallbacks(self):
        rule = RuleAdaptive()
        cold = replace(self.state.observables, candidates=tuple(
            replace(row, semantic_saturation=0, affective_saturation=0)
            for row in self.state.observables.candidates))
        self.assertEqual(rule.explain(replace(self.state, observables=cold)).action, 0)
        self.assertEqual(rule.explain(self.state).reason, 'lower_exposure')
        strained = replace(self.state.observables, fatigue_risk=.2, recovery_need=.2, consecutive_passes=2)
        item = self.state.pools[2][0]
        recovery = replace(item, affect=replace(item.affect, recovery_suitability=.6))
        active = replace(self.state, observables=strained,
                         pools=(*self.state.pools[:2], (recovery,), self.state.pools[3]))
        self.assertEqual(rule.explain(active).action, 2)
        self.assertEqual(rule.explain(replace(active, pools=(*active.pools[:2], (), active.pools[3]))).fallback_from, (2,))
        weak = replace(active, union_stm_scores=(('A', .9), ('B', .82), ('C', .5), ('D', .77)))
        self.assertEqual(rule.explain(weak).action, 3)
        self.assertEqual(rule.explain(weak).fallback_from, (2,))
        self.assertEqual(rule.explain(replace(weak, pools=(*weak.pools[:3], ()))).fallback_from, (2, 3))
        trend = replace(strained, consecutive_passes=0, watch_ratio_trend=-.15)
        self.assertEqual(rule.explain(replace(active, observables=trend)).action, 2)
        passes = replace(strained, consecutive_passes=0, recent_pass_rate=.5, recent_impressions=5)
        self.assertEqual(rule.explain(replace(active, observables=passes)).action, 2)

    def test_configuration_and_missing_features(self):
        for config in (lambda: DiversityGreedy(-.1), lambda: DiversityGreedy(lambda_aff=float('inf')),
                       lambda: AdaptiveThresholds(fatigue=float('nan')),
                       lambda: AdaptiveThresholds(min_recent_impressions=11)):
            with self.assertRaises(ValueError):
                config()
        with self.assertRaises(ValueError):
            decide(DiversityGreedy(), replace(self.state, observables=None))

    def test_both_exposure_metrics_are_measured_before_each_decision(self):
        source = replace(self.catalogue, records=tuple(
            replace(record, duration_seconds=10) for record in self.catalogue.records))
        a, b = [], []
        config = SimulatorConfig(horizon=3, start_intercept=-1000)
        runner = FourPoolRetriever(source)
        args = source, runner, FixedPool(0), (42, 73, 90), config
        self.assertEqual(episode(*args, 'backend', a.append), episode(*args, 'hybrid', b.append))
        self.assertEqual(a, b)
        self.assertEqual(a[0]['exposure'], {'backend': {'semantic': 0, 'affective': 0},
                                            'hybrid': {'semantic': 0, 'affective': 0}})
        self.assertEqual(a[1]['exposure']['backend']['semantic'], 0)
        self.assertGreater(a[1]['exposure']['hybrid']['semantic'], 0)
