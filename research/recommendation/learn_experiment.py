"""Train and compare local masked LinUCB and DQN on development-only seeds."""
import argparse
from collections import Counter
from dataclasses import asdict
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
from .evaluate import outcome_metrics
from .factorial import arm_factory, configuration, encoded, plan
from .four_pools import FourPoolRetriever, POOL_ORDER
from .learning import DQN, DQNConfig, GLOBAL_FEATURES, ITEM_FEATURES, LinUCB, LinUCBConfig, encode
from .reward import RewardConfig
from .runner import InteractionRunner
from .simulator import SyntheticSimulator

ROOT = Path(__file__).resolve().parents[2]


def atomic(path, write):
    temp = path.with_suffix(path.suffix + '.tmp')
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, data):
    atomic(path, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n'))


def train_episode(catalogue, retriever, learner, config, seeds, reward):
    simulator = SyntheticSimulator(catalogue, config)
    observation = simulator.reset(*seeds[:2], quality_seed=seeds[2])
    runner = InteractionRunner(catalogue, retriever, observation.onboarding_vector,
                               observation.categories, simulator=simulator,
                               observation=observation, horizon=min(config.horizon, len(catalogue.records)),
                               reward_config=reward, exposure_config=EXPOSURES['hybrid'])
    losses = []
    actions, available = Counter(), Counter()
    while not runner.end_reason:
        state, decision, _ = runner.step_policy(learner)
        action = decision.action
        actions[POOL_ORDER[action]] += 1
        available.update(name for name, enabled in zip(POOL_ORDER, state.availability) if enabled)
        value = runner.rewards[-1].scalar_reward
        data = encode(state)
        if isinstance(learner, DQN):
            following = encode(runner.state()) if not runner.end_reason else None
            loss = learner.update(data, action, value, following)
            if loss is not None:
                losses.append(loss)
        else:
            learner.update(data, action, value)
    return {'steps': len(runner.rewards), 'mean_reward': float(np.mean([r.scalar_reward for r in runner.rewards])),
            'mean_engagement': float(np.mean([r.engagement_reward for r in runner.rewards])),
            'mean_td_loss': float(np.mean(losses)) if losses else None,
            'optimizer_updates': len(losses), 'epsilon': learner.epsilon if isinstance(learner, DQN) else None,
            'action_counts': dict(actions), 'action_availability': dict(available)}


def checkpoint_train(directory, name, learner, seed_rows, run_episode, checkpoint_every, *, on_checkpoint=None):
    checkpoint = directory / f'{name}.pt'
    learner.training = True
    if isinstance(learner, DQN):
        learner.online.train()
    curve = []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        curve = saved['curve']
        if len(curve) > len(seed_rows) or [row['seeds'] for row in curve] != list(seed_rows[:len(curve)]):
            raise ValueError(f'Checkpoint seed history does not match {name}')
        learner.restore(saved['learner'])
    for index in range(len(curve), len(seed_rows)):
        seeds = seed_rows[index]
        row = run_episode(learner, seeds)
        curve.append({'episode': index + 1, 'seeds': seeds, **row})
        if len(curve) % checkpoint_every == 0 or len(curve) == len(seed_rows):
            atomic(checkpoint, lambda p: torch.save({'learner': learner.checkpoint(), 'curve': curve}, p))
            if on_checkpoint:
                on_checkpoint(curve)
    learner.freeze()
    save_json(directory / f'{name}_curve.json', curve)
    return curve


def metrics(row):
    outcome = row['outcomes']
    values = outcome_metrics(outcome)
    values.update({field: outcome['reward'][field]['mean']
                   for field in ('engagement_reward', 'scalar_reward')})
    for definition, (semantic, affective) in row['measured_exposure'].items():
        values[f'{definition}_semantic'] = semantic
        values[f'{definition}_affective'] = affective
    return values


def summarize(results):
    arms = {}
    differences = []
    pairings = (('DQN', 'LinUCB'), ('DQN', 'Uniform'), ('DQN', 'RuleAdaptive'),
                ('LinUCB', 'Uniform'), ('LinUCB', 'RuleAdaptive'))
    for arm, episodes in results.items():
        actions, fallbacks = Counter(), Counter()
        rows = [metrics(row) for row in episodes.values()]
        for row in episodes.values():
            actions.update(row['action_counts'])
            fallbacks.update(row['fallback_from_counts'])
        arms[arm] = {
            'means': {name: float(np.mean([row[name] for row in rows])) for name in rows[0]},
            'actions': dict(actions), 'fallback_from': dict(fallbacks),
            'fallback_steps': sum(row['fallback_steps'] for row in episodes.values()),
            'impressions': sum(row['outcomes']['impressions'] for row in episodes.values()),
            'like_observations': sum(row['outcomes']['like_observations'] for row in episodes.values()),
        }
    for treatment, control in pairings:
        left, right = results[treatment], results[control]
        if left.keys() != right.keys():
            raise ValueError('Paired evaluation seeds differ')
        profiles = {}
        for seeds in left:
            a, b = metrics(left[seeds]), metrics(right[seeds])
            profiles.setdefault(seeds[0], []).append({key: a[key] - b[key] for key in a})
        deltas = {p: {metric: float(np.mean([row[metric] for row in rows])) for metric in rows[0]}
                  for p, rows in profiles.items()}
        indices = np.random.default_rng(5506).integers(0, len(deltas), size=(2000, len(deltas)))
        summaries = {}
        for key in next(iter(deltas.values())):
            values = np.array([row[key] for row in deltas.values()])
            summaries[key] = {'difference': float(values.mean()),
                              'ci95': np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()
                              if len(deltas) >= 8 else None}
        differences.append({'treatment': treatment, 'control': control, 'profiles': len(deltas),
                            'per_profile': deltas, 'metrics': summaries})
    return {'arms': arms, 'paired': differences}


def evaluate(catalogue, retriever, design, learned, seed_rows, reward, penalties, rule, write):
    results = {}
    factory = arm_factory(design)
    for seeds in seed_rows:
        reference = factory(*seeds[:2])
        reference.pop('Relevance')
        arms = {**reference, 'SemanticGreedy': DiversityGreedy(penalties[0]),
                'CombinedGreedy': DiversityGreedy(*penalties), 'RuleAdaptive': rule,
                **learned}
        config = configuration(design['assignments'][str(seeds[0])])
        for name, model in arms.items():
            key = {'policy': name, 'seeds': seeds}
            row = episode(catalogue, retriever, model, seeds, config, 'hybrid',
                          lambda row: write({**key, **row}), reward_config=reward)
            results.setdefault(name, {})[seeds] = row
            write({'type': 'episode', **key, **row})
    return summarize(results)


def fingerprint(catalogue):
    data = sha256(catalogue.embeddings.tobytes())
    for record in catalogue.records:
        data.update(encoded(asdict(record)).encode())
    source = sha256()
    for folder in (ROOT / 'research/recommendation', ROOT / 'backend/user_state'):
        for path in sorted(folder.rglob('*.py')):
            if 'tests' not in path.parts:
                source.update(str(path.relative_to(ROOT)).encode())
                source.update(path.read_bytes())
    return {'catalogue': data.hexdigest(), 'source': source.hexdigest()}


def make_seeds(train_count, evaluation_count, n_seeds):
    # Training is outside the frozen development factorial and final namespaces.
    training = [(300000 + i, 310000 + i % 3, 320000 + i % 3) for i in range(train_count)]
    design = plan('development')
    evaluation = list(product(range(100000, 100000 + evaluation_count), range(n_seeds)))
    return training, [(profile, design['environment'][i], design['quality'][i]) for profile, i in evaluation]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'development'), default='smoke')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--train-episodes', type=int)
    parser.add_argument('--eval-profiles', type=int)
    parser.add_argument('--eval-seeds', type=int)
    parser.add_argument('--checkpoint-every', type=int, default=4)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--model-seed', type=int, default=5505)
    parser.add_argument('--beta', type=float, default=.2)
    parser.add_argument('--lambda-sem', type=float, default=.2)
    parser.add_argument('--lambda-aff', type=float, default=.2)
    parser.add_argument('--greedy-sem', type=float, default=.2)
    parser.add_argument('--greedy-aff', type=float, default=.2)
    configured = (('lin', LinUCBConfig()), ('dqn', DQNConfig()), ('rule', AdaptiveThresholds()))
    for prefix, config in configured:
        for name, value in asdict(config).items():
            parser.add_argument(f'--{prefix}-{name.replace("_", "-")}', dest=f'{prefix}_{name}',
                                type=type(value), default=value)
    args = parser.parse_args()
    try:
        reward = RewardConfig(args.beta, args.lambda_sem, args.lambda_aff)
        if args.lambda_sem + args.lambda_aff > 1e6:
            raise ValueError('Penalty sum exceeds the CPU learner numerical range (1e6)')
        DiversityGreedy(args.greedy_sem, args.greedy_aff)
        lin_config = LinUCBConfig(**{name: getattr(args, 'lin_' + name) for name in asdict(LinUCBConfig())})
        dqn_config = DQNConfig(**{name: getattr(args, 'dqn_' + name) for name in asdict(DQNConfig())})
        thresholds = AdaptiveThresholds(**{name: getattr(args, 'rule_' + name)
                                          for name in asdict(AdaptiveThresholds())})
        rule = RuleAdaptive(thresholds, DiversityGreedy(args.greedy_sem, args.greedy_aff))
        defaults = (4, 2, 1) if args.mode == 'smoke' else (128, 32, 3)
        counts = tuple(default if value is None else value for default, value in
                       zip(defaults, (args.train_episodes, args.eval_profiles, args.eval_seeds)))
        if (not 1 <= counts[0] <= 4096 or not 1 <= counts[1] <= 4096 or not 1 <= counts[2] <= 3
                or args.checkpoint_every < 1 or args.threads < 1 or not 0 <= args.model_seed < 2**63):
            raise ValueError('Invalid episode, profile, seed, checkpoint, or thread settings')
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    catalogue = load_local_database()
    retriever = FourPoolRetriever(catalogue)
    if len(catalogue.records) < 30:
        parser.error('The local benchmark needs at least 30 eligible videos')
    directory = args.output
    if not directory.exists():
        directory.mkdir(parents=True)
    lock = directory / '.running'
    lock.mkdir()
    try:
        execute(args, counts, catalogue, retriever, reward, lin_config, dqn_config, rule)
    finally:
        lock.rmdir()


def execute(args, counts, catalogue, retriever, reward, lin_config, dqn_config, rule):
    directory = args.output
    training, testing = make_seeds(*counts)
    design = plan('development')
    perm = np.random.default_rng(5507).permutation(4096)
    combinations = list(product(range(4), repeat=6))
    assignments = [combinations[index] for index in perm[:len(training)]]
    manifest = {'schema': 1, 'mode': args.mode, 'fingerprints': fingerprint(catalogue),
                'catalogue_size': len(catalogue.records), 'python': sys.version, 'torch': str(torch.__version__),
                'numpy': np.__version__, 'device': 'cpu', 'threads': args.threads,
                'numeric_environment': {key: os.environ.get(key) for key in
                                        ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
                'train_seeds': training, 'evaluation_seeds': testing, 'train_level_indices': assignments,
                'evaluation_level_indices': {str(row[0]): design['assignments'][str(row[0])] for row in testing},
                'reward': asdict(reward), 'linucb': asdict(lin_config), 'dqn': asdict(dqn_config),
                'exposures': {name: asdict(cfg) for name, cfg in EXPOSURES.items()},
                'greedy_weights': [args.greedy_sem, args.greedy_aff],
                'rule': asdict(rule), 'retrieval': asdict(retriever.config),
                'pool_order': POOL_ORDER, 'global_features': GLOBAL_FEATURES, 'item_features': ITEM_FEATURES,
                'model_seed': args.model_seed, 'checkpoint_every': args.checkpoint_every}
    path = directory / 'manifest.json'
    if path.exists():
        if not args.resume or encoded(json.loads(path.read_text())) != encoded(manifest):
            raise ValueError('Existing experiment requires --resume and identical configuration/source')
        if (directory / 'report.md').exists():
            print(f'Experiment already complete: {directory / "report.md"}')
            return
    else:
        if args.resume or any(path.name != '.running' for path in directory.iterdir()):
            raise ValueError('Use a fresh output directory for a new experiment')
        save_json(path, manifest)
    started = perf_counter()
    subprocess.run([sys.executable, '-B', '-m', 'unittest',
                    'research.recommendation.tests.test_learning'], cwd=ROOT, check=True)
    timing = {'validation_seconds': perf_counter() - started}
    learned = {'LinUCB': LinUCB(lin_config), 'DQN': DQN(dqn_config, args.model_seed)}
    curves = {}
    for name, model in learned.items():
        start = perf_counter()
        curves[name] = checkpoint_train(directory, name, model, training, lambda learner, seeds:
            train_episode(catalogue, retriever, learner, configuration(assignments[seeds[0] - 300000]),
                          seeds, reward), args.checkpoint_every)
        timing[f'{name}_seconds'] = perf_counter() - start
        print(f'{name} training ready ({timing[f"{name}_seconds"]:.1f}s this invocation)', flush=True)
    config = args.greedy_sem, args.greedy_aff
    start = perf_counter()
    result = {}

    def write_evaluation(path):
        with path.open('w') as file:
            result.update(evaluate(catalogue, retriever, design, learned, testing, reward, config, rule,
                                   lambda row: file.write(encoded(row) + '\n')))

    atomic(directory / 'evaluation.jsonl', write_evaluation)
    timing['evaluation_seconds'] = perf_counter() - start
    timing['total_seconds'] = perf_counter() - started
    result['timing'] = timing
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['peak_rss_bytes'] = peak_rss if sys.platform == 'darwin' else peak_rss * 1024
    save_json(directory / 'summary.json', result)
    from .learning_report import render
    render(directory, curves, result)
    print(f'Experiment report: {directory / "report.md"}')


if __name__ == '__main__':
    main()
