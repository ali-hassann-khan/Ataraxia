"""Unified research retrieval using the Stage 2 scoring and eligibility rules."""
from dataclasses import dataclass
from itertools import combinations

from .catalogue import Catalogue
from .retrieval import CandidateRetriever, RetrievalConfig, RetrievalResult, RetrievalState

POOL_ORDER = ('Current', 'Stable', 'Recovery', 'Diverse')


@dataclass(frozen=True)
class FourPoolResult:
    current: RetrievalResult
    stable: RetrievalResult
    recovery: RetrievalResult
    diverse: RetrievalResult

    @property
    def pools(self) -> tuple[RetrievalResult, ...]:
        return self.current, self.stable, self.recovery, self.diverse

    @property
    def availability_mask(self) -> tuple[bool, bool, bool, bool]:
        return (bool(self.current.candidates), bool(self.stable.candidates),
                bool(self.recovery.candidates), bool(self.diverse.candidates))

    def pairwise_overlap(self) -> dict[tuple[str, str], int]:
        """Number of shared canonical IDs for each pair of pools."""
        ids = ({item.video_id for item in pool.candidates} for pool in self.pools)
        return {(left, right): len(left_ids & right_ids)
                for (left, left_ids), (right, right_ids) in combinations(zip(POOL_ORDER, ids), 2)}


class FourPoolRetriever:
    """Keep one reusable catalogue index and no per-user or session state."""

    def __init__(self, catalogue: Catalogue, pool_size: int = 10):
        config = RetrievalConfig(main_k=pool_size, alternative_k=pool_size,
                                 history_rule='all', outside_main_only=True)
        self._retriever = CandidateRetriever(catalogue, config)

    @property
    def config(self) -> RetrievalConfig:
        return self._retriever.config

    def initialize_state(self, categories):
        """Initialize an onboarding vector using the existing category centroids."""
        return self._retriever.initialize_state(categories)

    def prepare_rankings(self, stm, ltm):
        return tuple(self._retriever.prepare_ranking(vector) for vector in (stm, ltm))

    def sufficient(self, rankings, excluded, target):
        return all(self._retriever.relevant_count(ranking, excluded, target) >= target
                   for ranking in rankings)

    def retrieve_pools(self, stm_vector, ltm_vector, served_ids, *, rankings=None) -> FourPoolResult:
        history = tuple(served_ids)
        short = RetrievalState(stm_vector, history)
        long = RetrievalState(ltm_vector, history)
        stm, ltm = rankings if rankings is not None else self.prepare_rankings(
            short.interest_vector, long.interest_vector)
        retrieve = self._retriever._retrieve
        return FourPoolResult(retrieve(short, 'relevant', None, ranking=stm),
                              retrieve(long, 'relevant', None, ranking=ltm),
                              retrieve(short, 'recovery', None, ranking=stm),
                              retrieve(short, 'diverse', None, ranking=stm))
