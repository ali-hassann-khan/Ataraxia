"""Worker-local inference resources. Session state belongs to the caller."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np
import torch

from research.recommendation.ablation import AblatedLinUCB
from research.recommendation.ablation_artifacts import catalogue_hash
from research.recommendation.catalogue import Catalogue, load_local_database, load_local_package
from research.recommendation.exposure import ExposureConfig
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.learning import LinUCBConfig, choose, encode
from research.recommendation.policy import PolicyState
from research.recommendation.runner import InteractionRunner

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / 'research/recommendation/FINAL_POLICY_FREEZE.json'
RUN1_SHA256 = '8feac3158cdeb35a8bb05fcb0a5563a5cd0182844c61e2e52bb75bf20b437822'
_load_lock = Lock()


@dataclass(frozen=True)
class Recommendation:
    action: int
    video_id: str
    scores: tuple[float | None, ...]


class RecommendationPolicy(Protocol):
    def recommend(self, state: PolicyState) -> Recommendation | None: ...


class FrozenPolicy:
    def __init__(self, freeze, checkpoint):
        entry = freeze['checkpoints']['NoBehaviour']['1']
        if (freeze['primary'], freeze['serving_replicate'], entry['sha256']) != (
                'NoBehaviour', 1, RUN1_SHA256):
            raise ValueError('Unexpected serving policy or checkpoint')
        data = Path(checkpoint).read_bytes()
        if sha256(data).hexdigest() != RUN1_SHA256:
            raise ValueError('Frozen checkpoint SHA-256 mismatch')
        model = AblatedLinUCB('NoBehaviour', LinUCBConfig(**freeze['linucb']))
        model.restore(torch.load(BytesIO(data), map_location='cpu', weights_only=True)['learner'])
        for array, shape in ((model.inverse, (4, 19, 19)), (model.b, (4, 19))):
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError('Invalid LinUCB parameters')
            array.setflags(write=False)
        model.freeze()
        self._model = model

    def features(self, state):
        return self._model.project(encode(state))

    def recommend(self, state):
        if not any(state.availability):
            return None
        data = self.features(state)
        # Preserve select_encoded's contraction order and floating point precision.
        values = np.einsum('ai,aij,aj->a', data.rows, self._model.inverse, self._model.b)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite LinUCB score')
        action = choose(values, data.mask)
        return Recommendation(action, state.pools[action][0].video_id,
                              tuple(float(v) if enabled else None for v, enabled in zip(values, data.mask)))


@dataclass(frozen=True)
class PolicyResources:
    catalogue: Catalogue
    retriever: FourPoolRetriever
    policy: RecommendationPolicy
    exposure: ExposureConfig

    def session(self, categories, public_observation, *, ltm=None, previous_session=None, session_gap=None):
        """Caller supplies current public category/affect exposure on each state refresh."""
        if public_observation is None:
            raise ValueError("Public exposure observation is required")
        categories = tuple(categories)
        onboarding = self.retriever.initialize_state(categories).interest_vector
        return InteractionRunner(self.catalogue, self.retriever, onboarding, categories,
                                 observation=public_observation, horizon=30,
                                 exposure_config=self.exposure, ltm=ltm,
                                 previous_session=previous_session, session_gap=session_gap)


@lru_cache(maxsize=1)
def _resources(package, checkpoint):
    freeze = json.loads(FREEZE.read_text())
    model = FrozenPolicy(freeze, checkpoint or ROOT / freeze['checkpoints']['NoBehaviour']['1']['path'])
    catalogue = load_local_package(package) if package else load_local_database()
    if catalogue_hash(catalogue) != freeze['catalogue']:
        raise ValueError('Eligible catalogue fingerprint mismatch')
    return PolicyResources(catalogue, FourPoolRetriever(catalogue), model,
                           ExposureConfig(**freeze['exposures']['hybrid']))


def worker_resources(*, package=None, checkpoint=None):
    """Initialize lazily after worker startup. Concurrent first requests share one load."""
    with _load_lock:
        return _resources(package, checkpoint)
