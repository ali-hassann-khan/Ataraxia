"""Verify archived Phase 4/5 controls before accepting them for Phase 6."""
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import file_digest, sha256
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .ablation import FEATURES
from .adaptive_demo import EXPOSURES
from .factorial import AXES, encoded
from .four_pools import POOL_ORDER
from .learn_experiment import ROOT
from .learn_factorial import split_configurations, training_plan
from .learning import GLOBAL_FEATURES, ITEM_FEATURES, WIDTH
from .retrieval import RetrievalConfig

BASELINES = ('Current', 'Stable', 'Recovery', 'Diverse', 'Uniform',
             'SemanticGreedy', 'CombinedGreedy', 'RuleAdaptive')
PHASE6_FILES = {'ablation.py', 'ablation_artifacts.py', 'ablation_experiment.py', 'ablation_report.py'}

# The only change to a legacy source file separates selection from input encoding.
NEW_SELECTOR = b"""    def select_pool(self, state):
        return self.select_encoded(encode(state))

    def select_encoded(self, encoded):
        rows = encoded.rows
"""
OLD_SELECTOR = b"""    def select_pool(self, state):
        encoded = encode(state)
        rows = encoded.rows
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_hash(*, legacy=False):
    source = sha256()
    for directory in (ROOT / 'research/recommendation', ROOT / 'backend/user_state'):
        for path in sorted(directory.rglob('*.py')):
            relative = path.relative_to(ROOT)
            if {'tests', 'local'} & set(relative.parts) or (legacy and path.name in PHASE6_FILES):
                continue
            data = path.read_bytes()
            if legacy and relative.as_posix() == 'research/recommendation/learning.py':
                require(data.count(NEW_SELECTOR) == 1, 'Cannot verify legacy LinUCB source')
                data = data.replace(NEW_SELECTOR, OLD_SELECTOR, 1)
            source.update(str(relative).encode())
            source.update(data)
    return source.hexdigest()


def catalogue_hash(catalogue):
    digest = sha256(catalogue.embeddings.tobytes())
    for row in catalogue.records:
        digest.update(encoded(asdict(row)).encode())
    return digest.hexdigest()


def hash_file(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def validate_outcome(row, reward):
    outcomes = row['outcomes']
    require(outcomes['impressions'] == outcomes['like_observations'] == 30
            and outcomes['end_reason'] == 'horizon'
            and sum(row['action_counts'].values()) == 30, 'Invalid archived episode count')
    sem, aff = row['measured_exposure']['hybrid']
    ratio = outcomes['mean_watch_ratio']
    likes = outcomes['likes'] / 30
    engagement = (1 - reward['beta']) * ratio + reward['beta'] * likes
    scalar = engagement - reward['lambda_sem'] * sem - reward['lambda_aff'] * aff
    logged = outcomes['reward']
    require(logged['missing_likes'] == 0 and logged['interactions'] == 30
            and all(np.isclose(logged[name]['mean'], value, atol=1e-12, rtol=0)
                    for name, value in zip(('engagement_reward', 'semantic_cost', 'affective_cost', 'scalar_reward'),
                                           (engagement, sem, aff, scalar))), 'Archived reward mismatch')


def archived_evaluation(folder, specs, names, key, reward):
    """Validate original shard identity, matched episode keys and sampled masks."""
    results = defaultdict(dict)
    groups = defaultdict(list)
    for index, seeds in specs:
        groups[index // 16].append((index, seeds))
    paths = sorted(folder.glob('shard-*.json'))
    require({path.name for path in paths} == {f'shard-{group:03}.json' for group in groups},
            f'Incomplete archived shards: {folder}')
    hashes = {}
    for path in paths:
        shard = read_json(path)
        index = int(path.stem.split('-')[-1])
        expected_specs = groups[index]
        require(encoded(shard['key']) == encoded({'key': key, 'specs': expected_specs}),
                f'Archived shard identity mismatch: {path}')
        expected = set(product(names, [tuple(seeds) for _, seeds in expected_specs]))
        seen = set()
        for row in shard['episodes']:
            name, seeds = row['policy'], tuple(row['seeds'])
            require((name, seeds) in expected and (name, seeds) not in seen,
                    f'Unexpected archived episode: {path}')
            seen.add((name, seeds))
            validate_outcome(row, reward)
            results[name][seeds] = row
        require(seen == expected, f'Missing archived episode: {path}')
        sampled = defaultdict(list)
        for row in shard['sampled_decisions']:
            action = row['decision']['action']
            require(type(action) is int and 0 <= action < 4 and row['availability'][action]
                    and row['decision']['video_id'] == row['feedback']['video_id'],
                    f'Invalid sampled action: {path}')
            sampled[row['policy'], tuple(row['seeds'])].append(row)
        require(set(sampled) == set(product(names, [tuple(expected_specs[0][1])])),
                f'Missing sampled decisions: {path}')
        for (name, seeds), rows in sampled.items():
            require([row['step'] for row in rows] == list(range(1, 31))
                    and len({row['decision']['video_id'] for row in rows}) == 30
                    and Counter(POOL_ORDER[row['decision']['action']] for row in rows) ==
                    Counter(results[name][seeds]['action_counts']), f'Invalid sampled history: {path}')
            results[name][seeds]['sampled_action_availability'] = {
                action: sum(row['availability'][i] for row in rows) for i, action in enumerate(POOL_ORDER)}
        hashes[path.name] = hash_file(path)
    return dict(results), hashes


def verify_archive(root: Path, catalogue, retrieval_config):
    manifest, split = (read_json(root / filename) for filename in ('manifest.json', 'splits.json'))
    require(manifest['mode'] == 'development' and (root / 'report.md').is_file()
            and (root / 'summary.json').is_file() and not (root / '.running').exists()
            and not list(root.rglob('*.tmp')), 'Phase 4/5 archive is not complete')
    require(manifest['fingerprints'] == {'catalogue': catalogue_hash(catalogue), 'source': source_hash(legacy=True)},
            'Phase 4/5 catalogue or legacy source fingerprint mismatch')
    expected_environment = {key: os.environ.get(key) for key in manifest['numeric_environment']}
    require(manifest['numpy'] == np.__version__ and manifest['torch'] == str(torch.__version__)
            and manifest['python'] == sys.version and manifest['device'] == 'cpu'
            and manifest['threads'] == torch.get_num_threads()
            and manifest['numeric_environment'] == expected_environment, 'Numerical environment differs from archive')
    require(encoded(manifest['axes']) == encoded(AXES)
            and encoded(manifest['exposures']) == encoded({key: asdict(value) for key, value in EXPOSURES.items()})
            and manifest['pool_order'] == list(POOL_ORDER)
            and manifest['global_features'] == list(GLOBAL_FEATURES)
            and manifest['item_features'] == list(ITEM_FEATURES)
            and len(FEATURES) == WIDTH
            and retrieval_config == RetrievalConfig(main_k=10, alternative_k=10, history_rule='all', outside_main_only=True),
            'Archived protocol differs')
    require(manifest['split_hash'] == sha256(encoded(split).encode()).hexdigest(), 'Archived split hash mismatch')
    expected = split_configurations()
    for name in ('training', 'validation'):
        require(encoded(split[name]) == encoded(expected[name]), 'Configuration assignment differs')
    require(manifest['milestones'] == [128, 512, 1024, 2048, 3072]
            and len(manifest['train_plans']) == 3, 'Unexpected archived training plan')
    expected_validation = [[i, [700000+i, 710000+j, 720000+j]]
                           for i, j in product(range(512), range(3))]
    require(manifest['validation'] == expected_validation and manifest['intermediate'] == expected_validation[:48],
            'Archived validation scenarios differ')
    identity = {'manifest': sha256(encoded(manifest).encode()).hexdigest(), 'evaluation': {}, 'checkpoints': {}}
    curves, targets, evaluation_requests = [], [], []
    # Freeze target probabilities from training histories before opening any evaluation results.
    for run, (assignment, seeds) in enumerate(manifest['train_plans'], 1):
        require(encoded((assignment, seeds)) == encoded(training_plan(run-1, 3072)),
                'Archive training keys or configuration alignment differ')
        requests = {}
        prior_curve = []
        for budget in manifest['milestones']:
            folder = root / f'run-{run}' / f'LinUCB-{budget:04}'
            path = folder / 'LinUCB.pt'
            key = f'run-{run}/LinUCB-{budget:04}'
            sha = hash_file(path)
            identity['checkpoints'][key] = sha
            data = torch.load(path, map_location='cpu', weights_only=True)
            curve = data['curve']
            require(len(curve)==budget and curve[:len(prior_curve)]==prior_curve
                    and [list(row['seeds']) for row in curve] == seeds[:budget]
                    and all(row['episode']==i and row['steps']==30
                            and sum(row['action_counts'].values())==30
                            and all(row['action_counts'].get(action,0) <= row['action_availability'].get(action,0)
                                    for action in POOL_ORDER)
                            for i,row in enumerate(curve,1)), f'Invalid archived training history: {key}')
            matrix, vector = data['learner']['inverse'], data['learner']['b']
            require(matrix.shape == (4, WIDTH, WIDTH) and vector.shape==(4,WIDTH)
                    and matrix.isfinite().all() and vector.isfinite().all()
                    and np.linalg.eigvalsh(matrix.numpy()).min() > 0, f'Invalid archived estimator: {key}')
            prior_curve = curve
            requests[budget] = (folder, key, sha)
        totals = Counter()
        for row in curve:
            totals.update(row['action_counts'])
        targets.append(tuple(totals[action] / (3072*30) for action in POOL_ORDER))
        curves.append(curve)
        evaluation_requests.append(requests)
    baseline, identity['evaluation']['baseline'] = archived_evaluation(
        root/'baselines', manifest['validation'], BASELINES,
        {'manifest': identity['manifest'], 'suite': 'baseline'}, manifest['reward'])
    full, early = [], []
    for requests in evaluation_requests:
        run_early = {}
        for budget, (folder, key, sha) in requests.items():
            final = budget == 3072
            outcomes, identity['evaluation'][key] = archived_evaluation(
                folder/'evaluation', manifest['validation'] if final else manifest['intermediate'],
                ('LinUCB',), {'checkpoint_sha256': sha, 'model': 'LinUCB'}, manifest['reward'])
            run_early[budget] = {seeds: row for seeds, row in outcomes['LinUCB'].items() if seeds[0]<700016}
        full.append(outcomes['LinUCB'])
        early.append(run_early)
    return manifest, split, identity, baseline, full, early, curves, targets
