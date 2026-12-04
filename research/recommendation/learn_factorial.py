"""Resumable factorial learning and matched validation. Held-out is manifest-only."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from .adaptive import AdaptiveThresholds, DiversityGreedy, RuleAdaptive
from .adaptive_demo import EXPOSURES, episode
from .catalogue import load_local_database
from .factorial import AXES, arm_factory, configuration, encoded
from .four_pools import FourPoolRetriever, POOL_ORDER
from .learn_experiment import (ROOT, atomic, checkpoint_train, fingerprint, metrics,
                               save_json, train_episode)
from .learning import DQN, DQNConfig, GLOBAL_FEATURES, ITEM_FEATURES, LinUCB, LinUCBConfig
from .reward import RewardConfig

MILESTONES = (128, 512, 1024, 2048, 3072)
RUNS = 3
VALIDATION_ENV = (710000, 710001, 710002)
VALIDATION_QUALITY = (720000, 720001, 720002)
SEED_POOL_SIZE = 32


def split_configurations():
    """Partition the full grid into eight balanced 512-row blocks before shuffling."""
    rng = np.random.default_rng(5510)
    labels = [rng.permutation(4) for _ in AXES]
    blocks = [[] for _ in range(8)]
    for row in product(range(4), repeat=len(AXES)):
        digits = [labels[i][level] for i, level in enumerate(row)]
        block = int(sum(digits[:3]) % 4 + 4 * (sum(digits[3:]) % 2))
        blocks[block].append(row)
    order = rng.permutation(8)
    splits = {}
    for name, indexes in (('training', order[:6]), ('validation', order[6:7]),
                          ('held_out', order[7:])):
        rows = [row for idx in indexes for row in blocks[idx]]
        splits[name] = [rows[index] for index in rng.permutation(len(rows))]
    return splits


def training_plan(run, size):
    """Unique profile per configuration, with independently shuffled seed schedules."""
    if not 0 <= run < RUNS or not 1 <= size <= 3072:
        raise ValueError('Invalid training run or size')
    rng = np.random.default_rng(np.random.SeedSequence([5511, run]))
    order = rng.permutation(3072)[:size].tolist()
    environment = rng.permutation(np.resize(np.arange(SEED_POOL_SIZE), size))
    quality = rng.permutation(np.resize(np.arange(SEED_POOL_SIZE), size))
    triples = [(400000 + 10000 * run + index, 500000 + 10000 * run + int(env),
                600000 + 10000 * run + int(item))
               for index, env, item in zip(order, environment, quality, strict=True)]
    return order, triples


def validation_specs(size, seed_count):
    return [(index, (700000 + index, VALIDATION_ENV[seed], VALIDATION_QUALITY[seed]))
            for index, seed in product(range(size), range(seed_count))]


def references(seeds, rule, penalties):
    policies = arm_factory({'policy_prefix': 730000})(*seeds[:2])
    policies.pop('Relevance')
    return {**policies, 'SemanticGreedy': DiversityGreedy(penalties[0]),
            'CombinedGreedy': DiversityGreedy(*penalties), 'RuleAdaptive': rule}


def read_chunk(path, token):
    value = json.loads(path.read_text())
    if value['key'] != token:
        raise ValueError(f'Invalid cached evaluation shard: {path}')
    return value['episodes']


def validate_shards(directory, specs, configs, shard_profiles, key, policy_factory, rollout):
    """Cache full episode summaries and sampled decisions. Publish one complete shard at a time."""
    directory.mkdir(parents=True, exist_ok=True)
    output = defaultdict(dict)
    grouped = defaultdict(list)
    for index, seeds in specs:
        grouped[index // shard_profiles].append((index, seeds))
    for shard, rows in grouped.items():
        token = json.loads(encoded({'key': key, 'specs': rows}))
        path = directory / f'shard-{shard:03}.json'
        if path.exists():
            results = read_chunk(path, token)
        else:
            results, details = [], []
            sample = rows[0][1]
            for index, seeds in rows:
                for name, policy in policy_factory(seeds).items():
                    def write(row):
                        details.append({'policy': name, 'seeds': seeds, **row})
                    summary = rollout(policy, seeds, configs[index], write if seeds == sample else None)
                    results.append({'policy': name, 'seeds': seeds, **summary})
            save_json(path, {'key': token, 'episodes': results, 'sampled_decisions': details})
            print(f'{directory.name}: validation shard {shard + 1} ({len(results)} episodes)', flush=True)
        expected = {(name, seeds) for _, seeds in rows for name in policy_factory(seeds)}
        actual = {(row['policy'], tuple(row['seeds'])) for row in results}
        if actual != expected or len(results) != len(expected):
            raise ValueError(f'Incomplete or duplicate validation episodes in {path}')
        for row in results:
            output[row['policy']][tuple(row['seeds'])] = {
                k: v for k, v in row.items() if k not in ('policy', 'seeds')}
    return dict(output)


def mean_metrics(episodes):
    values = [metrics(value) for value in episodes.values()]
    return {key: float(np.mean([row[key] for row in values])) for key in values[0]}


def paired_runs(treatments, controls):
    """Compute profile-paired effects; bootstrap profiles and training runs separately."""
    grids = []
    per_run = []
    for treatment, control in zip(treatments, controls, strict=True):
        if treatment.keys() != control.keys():
            raise ValueError('Paired policies have different validation episodes')
        by_profile = defaultdict(list)
        for seeds in sorted(treatment):
            a, b = metrics(treatment[seeds]), metrics(control[seeds])
            by_profile[seeds[0]].append({key: a[key] - b[key] for key in a})
        keys = list(next(iter(by_profile.values()))[0])
        values = np.array([[np.mean([row[key] for row in rows]) for key in keys]
                           for rows in by_profile.values()])
        grids.append(values)
        per_run.append(dict(zip(keys, values.mean(axis=0).tolist())))
    grid = np.stack(grids)
    runs, profiles, _ = grid.shape
    rng = np.random.default_rng(5512)
    index = rng.integers(0, profiles, size=(2000, profiles)) if profiles >= 8 else None
    estimates = {}
    for i, name in enumerate(keys):
        matrix = grid[:, :, i]
        if index is not None:
            conditional = matrix.mean(axis=0)[index].mean(axis=1)
            if runs > 1:
                run_index = rng.integers(0, runs, size=(2000, runs))
                crossed = matrix[run_index[:, :, None], index[:, None, :]].mean(axis=(1, 2))
            else:
                crossed = None
        else:
            conditional = crossed = None
        estimates[name] = {
            'delta': float(matrix.mean()),
            'profile_ci95': np.quantile(conditional, [.025, .975]).tolist() if conditional is not None else None,
            'crossed_ci95': np.quantile(crossed, [.025, .975]).tolist() if crossed is not None else None,
            'run_sd': float(matrix.mean(axis=1).std(ddof=1)) if runs > 1 else None,
        }
    return {'runs': runs, 'profiles': profiles, 'run_deltas': per_run, 'metrics': estimates}


def training_stats(curve):
    actions, availability = Counter(), Counter()
    for row in curve:
        actions.update(row['action_counts'])
        availability.update(row['action_availability'])
    return {'transitions': sum(row['steps'] for row in curve),
            'optimizer_updates': sum(row['optimizer_updates'] for row in curve),
            'actions': dict(actions), 'availability': dict(availability), 'epsilon': curve[-1]['epsilon'],
            'last_20_reward_mean': float(np.mean([row['mean_reward'] for row in curve[-20:]]))}


def evaluate_model(directory, specs, configs, shard_size, name, model, checkpoint, evaluate_episode):
    key = {'model': name, 'checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest()}
    return validate_shards(directory, specs, configs, shard_size, key,
                           lambda _: {name: model}, evaluate_episode)[name]


def check_manifest(args, manifest, splits):
    output = args.output
    path = output / 'manifest.json'
    split_path = output / 'splits.json'
    if path.exists():
        if not args.resume or encoded(json.loads(path.read_text())) != encoded(manifest):
            raise ValueError('Resume requires the same manifest, source and settings')
    else:
        if any(p.name not in ('.running', 'splits.json') for p in output.iterdir()):
            raise ValueError('Use a fresh output directory')
        if not split_path.exists():
            save_json(split_path, splits)
        elif encoded(json.loads(split_path.read_text())) != encoded(splits):
            raise ValueError('Frozen configuration splits differ')
        save_json(path, manifest)
    if encoded(json.loads(split_path.read_text())) != encoded(splits):
        raise ValueError('Frozen configuration splits differ')


def execute(args, catalogue, configs, reward, rule):
    lin_config, dqn_config = configs
    milestones = MILESTONES if args.mode == 'development' else (2, 4)
    val_size, seed_count = (512, 3) if args.mode == 'development' else (2, 1)
    if args.mode == 'smoke' and args.intermediate_profiles == 16:
        args.intermediate_profiles = 1
    if (not 1 <= args.runs <= RUNS or not 1 <= args.intermediate_profiles <= val_size
            or args.checkpoint_every < 1 or args.threads < 1
            or not 0 <= args.model_seed <= 2**63 - RUNS):
        raise ValueError('Invalid run, seed, thread or checkpoint settings')
    output = args.output
    splits = split_configurations()
    plans = [training_plan(i, milestones[-1]) for i in range(args.runs)]
    validation = validation_specs(val_size, seed_count)
    early = [(idx, seeds) for idx, seeds in validation if idx < args.intermediate_profiles]
    shard_size = args.intermediate_profiles
    manifest = {
        'version': 1, 'mode': args.mode, 'fingerprints': fingerprint(catalogue),
        'catalogue_size': len(catalogue.records), 'numpy': np.__version__, 'torch': str(torch.__version__),
        'python': sys.version, 'device': 'cpu', 'threads': args.threads,
        'numeric_environment': {key: os.environ.get(key) for key in
                                ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
        'split_hash': sha256(encoded(splits).encode()).hexdigest(), 'axes': AXES,
        'train_plans': plans, 'validation': validation, 'intermediate': early, 'milestones': milestones,
        'held_out': {'evaluation_supported': False, 'reserved_profile_start': 800000,
                     'reserved_environment': [810000, 810001, 810002],
                     'reserved_quality': [820000, 820001, 820002]},
        'reward': asdict(reward), 'linucb': asdict(lin_config), 'dqn': asdict(dqn_config),
        'rule': asdict(rule), 'greedy_weights': [args.greedy_sem, args.greedy_aff],
        'exposures': {name: asdict(config) for name, config in EXPOSURES.items()},
        'global_features': GLOBAL_FEATURES, 'item_features': ITEM_FEATURES, 'pool_order': POOL_ORDER,
        'model_seeds': [args.model_seed + i for i in range(args.runs)],
        'checkpoint_every': args.checkpoint_every,
    }
    check_manifest(args, manifest, splits)
    if (output / 'report.md').exists():
        print(f'Experiment already complete: {output / "report.md"}')
        return
    started = perf_counter()
    subprocess.run([sys.executable, '-B', '-m', 'unittest',
                    'research.recommendation.tests.test_learning', 'research.recommendation.tests.test_learn_factorial'],
                   cwd=ROOT, check=True)
    retriever = FourPoolRetriever(catalogue)
    val_configs = [configuration(row) for row in splits['validation'][:val_size]]
    train_configs = [configuration(row) for row in splits['training']]
    penalties = args.greedy_sem, args.greedy_aff

    def eval_episode(policy, seeds, config, log):
        return episode(catalogue, retriever, policy, seeds, config, 'hybrid',
                       log or (lambda _: None), reward_config=reward)

    def baseline(specs):
        return validate_shards(output / 'baselines', specs, val_configs, shard_size,
                               {'suite': 'baseline', 'manifest': sha256(encoded(manifest).encode()).hexdigest()},
                               lambda seeds: references(seeds, rule, penalties), eval_episode)

    # The early subset is exactly shard 0 and is reused in final validation.
    started_validation = perf_counter()
    early_baselines = baseline(early)
    validation_seconds = perf_counter() - started_validation
    training_seconds = 0.
    curves = {}
    intermediate = []
    completed = defaultdict(list)
    for run, (order, seed_plan) in enumerate(plans):
        run_directory = output / f'run-{run + 1}'
        run_directory.mkdir(exist_ok=True)
        for name, model in (('LinUCB', LinUCB(lin_config)), ('DQN', DQN(dqn_config, args.model_seed + run))):
            by_seed = dict(zip(seed_plan, order, strict=True))
            name_key = f'{name} run {run + 1}'

            def learn(agent, seeds):
                return train_episode(catalogue, retriever, agent, train_configs[by_seed[seeds]], seeds, reward)

            for milestone in milestones:
                milestone_dir = run_directory / f'{name}-{milestone:04}'
                milestone_dir.mkdir(exist_ok=True)
                path = milestone_dir / f'{name}.pt'
                if not path.exists():
                    previous_index = milestones.index(milestone) - 1
                    working = run_directory / f'{name}-latest'
                    working.mkdir(exist_ok=True)
                    latest = working / f'{name}.pt'
                    if not latest.exists() and previous_index >= 0:
                        previous = run_directory / f'{name}-{milestones[previous_index]:04}' / f'{name}.pt'
                        os.link(previous, latest)
                    t0 = perf_counter()
                    curve = checkpoint_train(
                        working, name, model, seed_plan[:milestone], learn, args.checkpoint_every,
                        on_checkpoint=lambda rows: print(f'{name_key}: trained {len(rows)}/{milestone}', flush=True))
                    training_seconds += perf_counter() - t0
                    os.link(latest, path)
                else:
                    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                    curve = checkpoint['curve']
                    model.restore(checkpoint['learner'])
                    model.freeze()
                if milestone == milestones[-1]:
                    curves[name_key] = curve
                final = milestone == milestones[-1]
                t0 = perf_counter()
                scores = evaluate_model(milestone_dir / 'evaluation', validation if final else early,
                                        val_configs, shard_size, name, model, path, eval_episode)
                validation_seconds += perf_counter() - t0
                if final:
                    completed[name].append(scores)
                early_scores = {seeds: value for seeds, value in scores.items() if seeds[0] < 700000 + len(early)//seed_count}
                row = {'run': run + 1, 'algorithm': name, 'episodes': milestone, 'early_metrics': mean_metrics(early_scores),
                       'training': training_stats(curve),
                       'early_scalar_delta_vs_uniform': paired_runs([early_scores], [early_baselines['Uniform']])['metrics']['scalar_reward']['delta']}
                save_json(milestone_dir / 'summary.json', row)
                intermediate.append(row)

    t0 = perf_counter()
    baselines = baseline(validation)
    validation_seconds += perf_counter() - t0
    comparison = {}
    for name in ('LinUCB', 'DQN'):
        for reference in ('Uniform', 'RuleAdaptive'):
            comparison[f'{name} minus {reference}'] = paired_runs(completed[name], [baselines[reference]] * args.runs)
    comparison['DQN minus LinUCB'] = paired_runs(completed['DQN'], completed['LinUCB'])
    raw = {'baselines': {name: arm_summary([rows]) for name, rows in baselines.items()},
           'learners': {name: arm_summary(rows) for name, rows in completed.items()},
           'paired': comparison, 'milestones': intermediate, 'elapsed_seconds': perf_counter() - started,
           'training_seconds': training_seconds, 'validation_seconds': validation_seconds}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    raw['peak_rss_bytes'] = peak if sys.platform == 'darwin' else peak * 1024
    save_json(output / 'summary.json', raw)
    from .factorial_learning_report import render
    render(output, raw, curves, len(validation), len(plans))
    print(f'Experiment report: {output / "report.md"}', flush=True)


def arm_summary(runs):
    means = [mean_metrics(rows) for rows in runs]
    actions, fallbacks = Counter(), Counter()
    fallback_steps = impressions = 0
    for rows in runs:
        for row in rows.values():
            actions.update(row['action_counts'])
            fallbacks.update(row['fallback_from_counts'])
            fallback_steps += row['fallback_steps']
            impressions += row['outcomes']['impressions']
    return {'means': {name: float(np.mean([row[name] for row in means])) for name in means[0]},
            'run_means': means, 'actions': dict(actions), 'fallback_from': dict(fallbacks),
            'fallback_steps': fallback_steps, 'impressions': impressions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'development'), default='development')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--resume', action='store_true', help='Start if absent or resume identical manifest')
    parser.add_argument('--runs', type=int, default=RUNS)
    parser.add_argument('--checkpoint-every', type=int, default=32)
    parser.add_argument('--intermediate-profiles', type=int, default=16)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--model-seed', type=int, default=5505)
    parser.add_argument('--beta', type=float, default=.2)
    parser.add_argument('--lambda-sem', type=float, default=.2)
    parser.add_argument('--lambda-aff', type=float, default=.2)
    parser.add_argument('--greedy-sem', type=float, default=.2)
    parser.add_argument('--greedy-aff', type=float, default=.2)
    defaults = (('lin', LinUCBConfig()), ('dqn', replace(DQNConfig(), epsilon_steps=46080, replay_capacity=32768)),
                ('rule', AdaptiveThresholds()))
    for prefix, config in defaults:
        for name, value in asdict(config).items():
            parser.add_argument(f'--{prefix}-{name.replace("_", "-")}', dest=f'{prefix}_{name}',
                                type=type(value), default=value)
    args = parser.parse_args()
    try:
        if args.threads < 1:
            raise ValueError('threads must be positive')
        reward = RewardConfig(args.beta, args.lambda_sem, args.lambda_aff)
        if args.lambda_sem + args.lambda_aff > 1e6:
            raise ValueError('Penalty sum exceeds the CPU learner numerical range (1e6)')
        settings = [type(config)(**{name: getattr(args, prefix + '_' + name) for name in asdict(config)})
                    for prefix, config in defaults]
        rule = RuleAdaptive(settings[2], DiversityGreedy(args.greedy_sem, args.greedy_aff))
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    catalogue = load_local_database()
    if len(catalogue.records) < 30:
        parser.error('The local benchmark needs at least 30 eligible videos')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running'
    lock.mkdir()
    try:
        execute(args, catalogue, settings[:2], reward, rule)
    finally:
        lock.rmdir()


if __name__ == '__main__':
    main()
