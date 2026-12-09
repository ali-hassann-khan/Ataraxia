from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from backend.recommendation.exclusions import pools_for, revision
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.tests.test_simulator import catalogue


class ExclusionTests(TestCase):
    def setUp(self):
        source = catalogue()
        self.retriever = FourPoolRetriever(source)
        self.bundle = SimpleNamespace(retriever=self.retriever, catalogue=source)
        self.direction = tuple(source.embeddings[0])
        self.snapshot = {'stm': self.direction}

    def pools(self, current, previous, settings):
        return pools_for(self.bundle,self.snapshot,self.direction,current,previous,settings)

    def test_oldest_first_and_duplicate_membership(self):
        with patch.object(self.retriever, 'prepare_rankings', wraps=self.retriever.prepare_rankings) as rank:
            pools, diagnostic = self.pools([], (('A',), ('B',), ('A',)), (10, 1, True))
        rank.assert_called_once()
        self.assertEqual(diagnostic['effective_window'], 0)
        self.assertEqual(diagnostic['reason'], 'insufficient_relevant_candidates')
        self.assertEqual(pools.current.candidates[0].video_id, 'A')
        pools, diagnostic = self.pools([], (('B',), ('A',)), (10, 1, True))
        self.assertEqual(diagnostic['effective_window'], 1)
        self.assertEqual(diagnostic['excluded_videos'], 1)
        self.assertEqual(pools.current.candidates[0].video_id, 'A')

    def test_strict_and_exhausted_preserve_current_session(self):
        pools, diagnostic = self.pools(['B'], (('A',),), (10, 1, False))
        self.assertFalse(any(pools.availability_mask))
        self.assertEqual(diagnostic['remaining_eligible'], 0)
        pools, diagnostic = self.pools(['A','B'], (('A',),), (10, 1, True))
        self.assertFalse(any(pools.availability_mask))
        self.assertEqual(diagnostic['reason'], 'catalogue_exhausted')
        self.assertEqual(diagnostic['excluded_videos'], 2)

    def test_disabled_parity_and_snapshot_revision(self):
        actual, diagnostics = self.pools([], (('A',),), (0, 10, True))
        self.assertEqual(actual,self.retriever.retrieve_pools(self.direction,self.direction,[]))
        self.assertIsNone(diagnostics)
        self.assertIsNone(revision((0, 10, True), (('A',),)))
        self.assertNotEqual(revision((10, 10, True), (('A',),)),revision((10, 10, True), (('B',),)))
