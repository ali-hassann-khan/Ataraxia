"""Run paired Stage 5B comparisons and save public decision snapshots as JSONL."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
 
from .catalogue import load_local_database
from .exposure import ExposureConfig
from .four_pools import FourPoolRetriever, POOL_ORDER
from .ltm import LTMConfig
from .policy import FixedPool, PolicyState, decide, policies
from .reward import add_reward_options, reward_from_args
from .runner import InteractionRunner
from .simulator import LikeConfig, SimulatorConfig, SyntheticSimulator
from .simulator.profiles import generate_profile
from .stm import STMConfig

SPLITS = {
    'development': (tuple(range(1000, 1064)), (901, 902, 903), (1901, 1902, 1903)),
    'final': (tuple(range(2000, 2128)), tuple(range(1101, 1107)), tuple(range(2101, 2107))),
}
CONFIG = SimulatorConfig(like=LikeConfig())


def compare_snapshot(state, arms):
    """Compare choices on a shared state without sampling counterfactual outcomes."""
    return {name: decide(policy, state) for name, policy in arms.items()}


def replay_snapshot(row, arms):
    return compare_snapshot(PolicyState.from_dict(row['state']), arms)


def rollout(catalogue, retriever, policy, seeds, *, config=CONFIG, log=None, include_observables=True,
            reward_config=None, exposure_config=ExposureConfig()):
    profile, environment, quality = seeds
    simulator = SyntheticSimulator(catalogue, config)
    public = simulator.reset(profile, environment, quality_seed=quality)
    runner = InteractionRunner(catalogue, retriever, public.onboarding_vector, public.categories,
                               simulator=simulator, observation=public,
                               horizon=min(config.horizon, len(catalogue.records)) or None,
                               include_observables=include_observables, reward_config=reward_config,
                               exposure_config=exposure_config)
    categories = Counter()
    recovery = []
    fallbacks = 0
    duplicates = 0
    while not runner.end_reason:
        state, decision, (feedback, weight) = runner.step_policy(policy)
        record = catalogue.records[catalogue.id_to_row[feedback.video_id]]
        categories[record.category] += 1
        recovery.append(record.recovery_suitability)
        fallbacks += isinstance(policy, FixedPool) and decision.action != policy.action
        duplicates += len({pool[0].video_id for pool in state.pools if pool}) < sum(state.availability)
        if log:
            args = (state, decision, feedback, weight, runner.observation)
            if reward_config is not None:
                args += (runner.rewards[-1],)
            log(*args)
    feedback = runner.feedback
    total = len(feedback)
    observed_likes = [item.liked for item in feedback if item.liked is not None]
    category_order = [catalogue.records[catalogue.id_to_row[item.video_id]].category for item in feedback]
    repeats = sum(a == b for a, b in zip(category_order, category_order[1:]))
    observation = runner.observation
    outcomes = {
        'impressions': total, 'mean_watch_ratio': sum(item.watch_ratio for item in feedback) / total if total else None,
        'watch_seconds': sum(item.watch_duration for item in feedback),
        'completions': sum(item.completed for item in feedback),
        'passes': sum(item.immediate_pass for item in feedback),
        'likes': sum(observed_likes), 'like_observations': len(observed_likes),
        'distinct_categories': len(categories), 'category_counts': dict(categories),
        'adjacent_category_repeats': repeats, 'adjacent_pairs': max(0, total - 1),
        'mean_item_recovery_annotation': sum(recovery) / total if total else None,
        'category_exposure': observation.category_exposure, 'affect_exposure': observation.affect_exposure,
        'fallbacks': fallbacks, 'duplicate_head_steps': duplicates, 'end_reason': runner.end_reason,
    }

    if reward_config is not None:
        outcomes['reward'] = summarize_rewards(runner.rewards)
    return outcomes


def summarize_rewards(rewards):
    summary = {'interactions': len(rewards), 'missing_likes': sum(r.like_missing for r in rewards)}
    for field in ('engagement_reward', 'semantic_cost', 'affective_cost', 'scalar_reward'):
        values = [getattr(reward, field) for reward in rewards]
        scale = max(map(abs, values), default=0)
        mean = (scale * (math.fsum(value / scale for value in values) / len(values))
                if scale else 0.0)
        summary[field] = {
            'mean': mean if values else None,
            'min': min(values, default=None), 'max': max(values, default=None),
        }
    return summary


def profile_distribution(catalogue, split):
    """Initialize profiles only. Never sample responses or advance an episode."""
    seeds, _, _ = SPLITS[split]
    categories = sorted({record.category for record in catalogue.records})
    retriever = FourPoolRetriever(catalogue)
    counts = Counter(dict.fromkeys(categories, 0))
    pairs = Counter()
    alignments = []
    for seed in seeds:
        profile = generate_profile(retriever, categories, CONFIG, seed)
        counts.update(profile.categories)
        pairs[profile.categories] += 1
        alignments.append(float(profile.interest @ profile.onboarding))
    return {'split': split, 'profiles': len(seeds), 'category_counts': dict(counts),
            'pair_counts': {' / '.join(pair): count for pair, count in sorted(pairs.items())},
            'initial_cosine_min_median_max': np.quantile(alignments, [0, .5, 1]).tolist()}


def outcome_metrics(row):
    def rate(count, denominator):
        return row[count] / row[denominator] if row[denominator] else None

    return {
        'watch_ratio': row['mean_watch_ratio'], 'watch_seconds': row['watch_seconds'],
        'completion_rate': rate('completions', 'impressions'),
        'pass_rate': rate('passes', 'impressions'),
        'like_rate': rate('likes', 'like_observations'),
        'distinct_categories': row['distinct_categories'],
        'adjacent_repeat_rate': rate('adjacent_category_repeats', 'adjacent_pairs'),
        'mean_item_recovery_annotation': row['mean_item_recovery_annotation'],
    }


def paired_summary(profiles, environments, treatment, baseline):
    """Average matched seed differences within profile, then bootstrap profiles."""
    deltas = {}
    for profile in profiles:
        pairs = [(outcome_metrics(treatment[profile, seed]), outcome_metrics(baseline[profile, seed]))
                 for seed in environments]
        deltas[str(profile)] = {}
        for metric in pairs[0][0]:
            differences = [left[metric] - right[metric] for left, right in pairs
                           if left[metric] is not None and right[metric] is not None]
            deltas[str(profile)][metric] = {
                'delta': float(np.mean(differences)) if differences else None,
                'matched_seed_pairs': len(differences),
            }

    intervals = {}
    for metric in next(iter(deltas.values())):
        values = np.array([row[metric]['delta'] for row in deltas.values()
                           if row[metric]['delta'] is not None])
        rng = np.random.default_rng(5106)
        boot = rng.choice(values, size=(2000, len(values))).mean(axis=1) if len(values) > 1 else None
        intervals[metric] = {
            'profiles': len(values), 'mean_delta': float(values.mean()) if len(values) else None,
            'ci95': np.quantile(boot, [.025, .975]).tolist() if boot is not None else None,
        }
    return {'baseline': 'Current', 'per_profile': deltas, 'profile_clustered': intervals}


def run(catalogue, split, write, *, policy_factory=policies, seed_plan=None,
        profile_config=None, detailed=lambda profile: True, summarize=True, reward_config=None,
        exposure_config=ExposureConfig()):
    """Compare named policy factories against a shared Current baseline."""
    profiles, environments, qualities = seed_plan or SPLITS[split]
    retriever = FourPoolRetriever(catalogue)
    results = {}
    agreement = Counter()
    snapshots = 0
    for profile, (environment, quality) in product(profiles, zip(environments, qualities)):
        seeds = (profile, environment, quality)
        arms = policy_factory(profile, environment)
        config = profile_config(profile) if profile_config else CONFIG
        save_details = detailed(profile)
        if arms.get('Current') != FixedPool(0):
            raise ValueError('Paired comparisons require a named Current fixed-pool baseline')
        for name, policy in arms.items():
            def log(state, decision, feedback, weight, observation, reward=None):
                nonlocal snapshots
                choices = None
                if name == 'Current':
                    choices = compare_snapshot(state, arms)
                    snapshots += 1
                    for key, value in choices.items():
                        agreement[key] += value.video_id == decision.video_id
                if save_details:
                    row = {'type': 'decision', 'seeds': seeds, 'policy': name, 'state': asdict(state),
                           'availability': state.availability, 'decision': asdict(decision),
                           'outcome': asdict(feedback), 'ltm_feedback_weight': weight,
                           'next_observation': asdict(observation)}
                    if reward is not None:
                        row['reward'] = asdict(reward)
                    if choices is not None:
                        row['same_history_choices'] = {key: asdict(value) for key, value in choices.items()}
                    write(row)

            reward_options = {'reward_config': reward_config} if reward_config is not None else {}
            if exposure_config != ExposureConfig():
                reward_options['exposure_config'] = exposure_config
            result = rollout(catalogue, retriever, policy, seeds, config=config,
                             log=log if save_details or name == 'Current' else None, **reward_options)
            results.setdefault(name, {})[profile, environment] = result
            write({'type': 'episode', 'seeds': seeds, 'policy': name, 'outcomes': result})
    write({'type': 'same_history_summary', 'source': 'Current', 'snapshots': snapshots,
           'agreement_counts': dict(agreement)})
    if summarize:
        report(profiles, environments, results, agreement, snapshots, write)


def report(profiles, environments, results, agreement, snapshots, write):
    for name, episodes in results.items():
        rows = list(episodes.values())
        impressions = sum(row['impressions'] for row in rows)
        fallbacks = sum(row['fallbacks'] for row in rows)
        summary = paired_summary(profiles, environments, episodes, results['Current'])
        absolute = {}
        metrics = [outcome_metrics(row) for row in rows]
        for key in metrics[0]:
            observed = [row[key] for row in metrics if row[key] is not None]
            absolute[key] = float(np.mean(observed)) if observed else None
        frequency = fallbacks / impressions if impressions else None
        write({'type': 'policy_summary', 'policy': name, 'absolute_episode_means': absolute,
               'impressions': impressions, 'fallbacks': fallbacks, 'fallback_frequency': frequency,
               **summary})
        print(f'{name}: metrics={absolute} | fallback={fallbacks}/{impressions} '
              f'| snapshot agreement={agreement[name]}/{snapshots}')
        for metric, stats in summary['profile_clustered'].items():
            print(f'  {metric} vs Current: {stats}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SPLITS, default='development')
    parser.add_argument('--output', type=Path, help='New local JSONL file')
    parser.add_argument('--profiles-only', action='store_true', help='Summarize initialization without rollouts')
    add_reward_options(parser)
    parser.add_argument('--exposure', choices=('backend', 'normalized'), default='backend')
    parser.add_argument('--exposure-k', type=int, default=10)
    parser.add_argument('--exposure-gamma', type=float, default=.2)
    parser.add_argument('--exposure-alpha', type=float, default=1)
    args = parser.parse_args()
    reward_config = reward_from_args(parser, args)
    try:
        exposure_config = ExposureConfig(args.exposure, args.exposure_k, args.exposure_gamma,
                                         args.exposure_alpha)
    except ValueError as error:
        parser.error(str(error))
    if args.profiles_only and reward_config is not None:
        parser.error('Reward logging requires a rollout output')
    if args.profiles_only == (args.output is not None):
        parser.error('Specify exactly one of --profiles-only or --output')
    catalogue = load_local_database()
    if args.profiles_only:
        print(json.dumps(profile_distribution(catalogue, args.split), indent=2))
        return
    fingerprint = sha256(catalogue.embeddings.tobytes())
    for record in catalogue.records:
        fingerprint.update(json.dumps(asdict(record), sort_keys=True).encode())
    source_fingerprint = sha256()
    for path in sorted(Path(__file__).parent.rglob('*.py')):
        if 'tests' not in path.parts:
            source_fingerprint.update(path.relative_to(Path(__file__).parent).as_posix().encode())
            source_fingerprint.update(path.read_bytes())
    with args.output.open('x', encoding='utf-8') as output:
        def write(row):
            output.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')

        write({'type': 'manifest', 'schema': 2, 'split': args.split,
               'seed_plan': SPLITS[args.split], 'bootstrap': {'seed': 5106, 'replicates': 2000}, 'catalogue_sha256': fingerprint.hexdigest(),
               'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               'source_sha256': source_fingerprint.hexdigest(),
               'numpy': np.__version__, 'python': platform.python_version(),
               'simulator': asdict(CONFIG), 'stm': asdict(STMConfig()), 'ltm': asdict(LTMConfig()),
               'retrieval': asdict(FourPoolRetriever(catalogue).config),
               'policy_rng': 'SeedSequence([5105, profile, environment]) -> uint32; spawn_key=(step,)',
               'pool_order': POOL_ORDER, 'policy_names': tuple(policies(0, 0)),
               'exposure_config': asdict(exposure_config),
               **({'reward_config': asdict(reward_config)} if reward_config is not None else {})})
        run(catalogue, args.split, write, reward_config=reward_config, exposure_config=exposure_config)


if __name__ == '__main__':
    main()
