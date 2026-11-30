"""Frozen factorial plans and resumable, independently executable evaluation shards."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np

from .catalogue import load_local_database
from .evaluate import CONFIG, report, run
from .four_pools import FourPoolRetriever
from .ltm import LTMConfig
from .policy import UniformAvailable, policies
from .reward import add_reward_options, reward_from_args
from .stm import STMConfig

AXES = {
    'start_intercept': (1.5, 1.75, 2.25, 2.5),
    'affinity_weight': (1.5, 1.75, 2.25, 2.5),
    'repetition_weight': (0, .25, 1, 2),
    'drift': ((0, 0), (.01, .0025), (.02, .005), (.03, .0075)),
    'like_intercept': (-4.75, -4.25, -3.75, -3.25),
    'watch_intercept': (-.5, -.25, .25, .5),
}
CONDITIONS = ('homogeneous', 'heterogeneous')
BATCH_SIZE = 32


def plan(split):
    index = ('development', 'final').index(split)
    base = (index + 1) * 100_000
    n_seeds = (3, 6)[index]
    combinations = tuple(product(range(4), repeat=len(AXES)))
    permutation = np.random.default_rng(np.random.SeedSequence([5107, index])).permutation(len(combinations))
    return {
        'version': 1, 'split': split, 'axes': {key: list(values) for key, values in AXES.items()},
        'assignments': {str(base + i): combinations[row] for i, row in enumerate(permutation)},
        'environment': tuple(range(base + 10_000, base + 10_000 + n_seeds)),
        'quality': tuple(range(base + 20_000, base + 20_000 + n_seeds)),
        'policy_prefix': base + 30_000,
        'detailed_profiles': tuple(base + i for i in range(0, 4096, 128)),
        'batch_size': BATCH_SIZE,
    }


def configuration(levels):
    values = {key: choices[level] for (key, choices), level in zip(AXES.items(), levels, strict=True)}
    rate, noise = values.pop('drift')
    like = replace(CONFIG.like, intercept=values.pop('like_intercept'))
    return replace(CONFIG, **values, interest_rate=rate, transition_noise=noise, like=like)


def arm_factory(profile_plan):
    def arms(profile, environment):
        result = policies(profile, environment)
        # Encode the complete tuple without restricting it to a collision-prone uint32.
        seed = (profile_plan['policy_prefix'] << 64) | (profile << 32) | environment
        result['Uniform'] = UniformAvailable(seed)
        return result
    return arms


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def publish(path, produce):
    """Publish a complete file atomically, without replacing another worker's output."""
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as file:
        temporary = Path(file.name)
        try:
            produce(lambda row: file.write(encoded(row) + '\n'))
            file.flush()
            os.fsync(file.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink()


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    expected = {split: plan(split) for split in ('development', 'final')}
    path = root / 'design.json'
    try:
        publish(path, lambda write: write(expected))
    except FileExistsError:
        if path.read_text().strip() != encoded(expected):
            raise ValueError('Frozen design differs. Use a new directory for a different design.')


def manifest(catalogue, design, condition, full, reward_config=None):
    catalogue_hash = sha256(catalogue.embeddings.tobytes())
    for record in catalogue.records:
        catalogue_hash.update(encoded(asdict(record)).encode())
    source = sha256()
    for path in sorted(Path(__file__).parent.rglob('*.py')):
        if 'tests' not in path.parts:
            source.update(path.relative_to(Path(__file__).parent).as_posix().encode())
            source.update(path.read_bytes())
    return {
        'type': 'manifest', 'schema': 3, 'design_sha256': sha256(encoded(design).encode()).hexdigest(),
        'catalogue_sha256': catalogue_hash.hexdigest(), 'source_sha256': source.hexdigest(),
        'condition': condition, 'split': design['split'], 'full_logging': full,
        'python': platform.python_version(), 'numpy': np.__version__,
        'numeric_environment': {key: os.environ.get(key) for key in
                                ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS')},
        'simulator': asdict(CONFIG), 'stm': asdict(STMConfig()), 'ltm': asdict(LTMConfig()),
        'retrieval': asdict(FourPoolRetriever(catalogue).config),
        **({'reward_config': asdict(reward_config)} if reward_config is not None else {}),
        'policy_seed_encoding': '(prefix << 64) | (profile << 32) | environment',
    }


def execute(root, design, condition, first, stop, full, reward_config=None):
    catalogue = load_local_database()
    metadata = manifest(catalogue, design, condition, full, reward_config)
    directory = root / design['split'] / condition
    directory.mkdir(parents=True, exist_ok=True)
    profiles = tuple(sorted(map(int, design['assignments'])))
    detailed = set(design['detailed_profiles'])
    for batch in range(first, stop):
        path = directory / f'batch-{batch:03}.jsonl'
        header = {**metadata, 'batch': batch}
        if path.exists():
            with path.open() as file:
                if json.loads(file.readline()) != header:
                    raise ValueError(f'Checkpoint metadata mismatch: {path}')
            continue

        def produce(write):
            write(header)
            run(catalogue, design['split'], write, policy_factory=arm_factory(design),
                seed_plan=(profiles[batch * BATCH_SIZE:(batch + 1) * BATCH_SIZE],
                           design['environment'], design['quality']),
                profile_config=(lambda profile: configuration(design['assignments'][str(profile)]))
                if condition == 'heterogeneous' else None,
                detailed=lambda profile: full or profile in detailed, summarize=False,
                reward_config=reward_config)

        publish(path, produce)
        print(f'Completed {condition} batch {batch:03}', flush=True)


def summarize(root, design, condition):
    directory = root / design['split'] / condition
    profiles = tuple(sorted(map(int, design['assignments'])))
    environments = design['environment']
    quality_by_seed = dict(zip(environments, design['quality'], strict=True))
    arm_names = tuple(policies(0, 0))
    results = {name: {} for name in arm_names}
    agreement = Counter()
    snapshots = 0
    reference = None
    for batch in range(4096 // BATCH_SIZE):
        with (directory / f'batch-{batch:03}.jsonl').open() as file:
            header = json.loads(file.readline())
            if (header.pop('batch') != batch or header['condition'] != condition
                    or header['design_sha256'] != sha256(encoded(design).encode()).hexdigest()
                    or (reference is not None and reference != header)):
                raise ValueError('Checkpoint metadata mismatch')
            reference = header
            expected = set(product(profiles[batch * BATCH_SIZE:(batch + 1) * BATCH_SIZE], environments))
            seen = {name: set() for name in arm_names}
            summary = None
            for line in file:
                row = json.loads(line)
                if row['type'] == 'episode':
                    profile, environment, quality = row['seeds']
                    key = profile, environment
                    name = row['policy']
                    if key not in expected or key in seen[name] or quality != quality_by_seed[environment]:
                        raise ValueError('Unexpected or duplicate episode')
                    seen[name].add(key)
                    results[name][key] = row['outcomes']
                elif row['type'] == 'same_history_summary':
                    if summary is not None:
                        raise ValueError('Duplicate batch summary')
                    summary = row
            if summary is None or any(keys != expected for keys in seen.values()):
                raise ValueError('Incomplete batch')
            snapshots += summary['snapshots']
            agreement.update(summary['agreement_counts'])
    def produce(write):
        write(reference)
        write({'type': 'same_history_summary', 'snapshots': snapshots, 'agreement_counts': dict(agreement)})
        report(profiles, environments, results, agreement, snapshots, write)
    publish(directory / 'summary.jsonl', produce)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run', 'summarize'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--split', choices=('development', 'final'), default='development')
    parser.add_argument('--condition', choices=CONDITIONS, default='heterogeneous')
    parser.add_argument('--first-batch', type=int, default=0)
    parser.add_argument('--stop-batch', type=int, default=4096 // BATCH_SIZE)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--confirm-final', action='store_true')
    add_reward_options(parser)
    args = parser.parse_args()
    reward_config = reward_from_args(parser, args)
    if args.command != 'run' and reward_config is not None:
        parser.error('Reward settings apply only to run')
    if args.command == 'freeze':
        freeze(args.root)
        return
    if args.split == 'final' and not args.confirm_final:
        parser.error('Final access requires --confirm-final after policy freeze')
    if not 0 <= args.first_batch < args.stop_batch <= 4096 // BATCH_SIZE:
        parser.error('Invalid half-open batch range')
    design = json.loads((args.root / 'design.json').read_text())[args.split]
    if encoded(design) != encoded(plan(args.split)):
        parser.error('Frozen assignment does not match this design version')
    if args.command == 'run':
        execute(args.root, design, args.condition, args.first_batch, args.stop_batch, args.full,
                reward_config=reward_config)
    else:
        summarize(args.root, design, args.condition)


if __name__ == '__main__':
    main()
