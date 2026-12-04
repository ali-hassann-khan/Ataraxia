"""Phase 6.2: matched variable-length training and frozen development evaluation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from .ablation import AblatedLinUCB
from .ablation_artifacts import catalogue_hash, hash_file, read_json, require, source_hash
from .ablation_experiment import run_jobs
from .adaptive_demo import EXPOSURES
from .catalogue import load_local_database
from .factorial import configuration, encoded
from .four_pools import FourPoolRetriever, POOL_ORDER
from .learn_experiment import atomic, save_json
from .learn_factorial import MILESTONES, training_plan
from .learning import DQN, DQNConfig, LinUCB, LinUCBConfig, encode
from .reward import RewardConfig
from .runner import InteractionRunner
from .session_evaluation import (
    LOCAL, archive_controls, balanced_blocks, check_30, evaluate_prefixes,
    metrics as prefix_metrics, policy_for, table,
)
from . import session_evaluation
from .simulator import SyntheticSimulator

LENGTHS = (10, 30, 60, 100, 130)
MODELS = ('FullLinUCB', 'NoBehaviour', 'DQN')
REFERENCES = ('Uniform', 'RuleAdaptive')
FIXED_BUDGET = 3072 * 30
CHECKPOINT_INTERVAL = 32
ARCHIVE = LOCAL / 'phase45_factorial_development'
ABLATION = LOCAL / 'phase6_development'


def schedules(source):
    plans, budgets = [], []
    for run in range(3):
        indices, seeds = training_plan(run, MILESTONES[-1])
        require(encoded((indices, seeds)) == encoded(source['train_plans'][run]),
                'Training assignments differ from the archived experiment')
        require(sorted(indices) == list(range(MILESTONES[-1])), 'Invalid training coverage')
        rng = np.random.default_rng(np.random.SeedSequence([5620, run]))
        lengths = np.concatenate([rng.permutation(LENGTHS) for _ in range((len(indices)+4)//5)])
        lengths = [int(n) for n in lengths[:len(indices)]]
        plans.append(list(zip(indices, seeds, lengths, strict=True)))
        cumulative = np.cumsum(lengths)
        budgets.append({milestone: int(np.argmin(np.abs(cumulative - milestone * 30))) + 1
                        for milestone in MILESTONES})
    return plans, budgets


def init_worker(catalogue, train_configs, val_configs, source, archived_models):
    global worker
    session_evaluation.init_worker(catalogue, val_configs, source, archived_models)
    catalogue, retriever, *_ = session_evaluation.worker
    worker = catalogue, retriever, train_configs, val_configs, source, {}


def create_model(name, run, epsilon_steps=None):
    source = worker[4]
    if name == 'DQN':
        config = DQNConfig(**source['dqn'])
        if epsilon_steps is not None:
            config = replace(config, epsilon_steps=epsilon_steps)
        return DQN(config, source['model_seeds'][run-1])
    config = LinUCBConfig(**source['linucb'])
    return LinUCB(config) if name == 'FullLinUCB' else AblatedLinUCB(name, config)


def train_episode(model, config, seeds, horizon):
    catalogue, retriever, _, _, source, _ = worker
    simulator = SyntheticSimulator(catalogue, replace(config, horizon=horizon))
    public = simulator.reset(*seeds[:2], quality_seed=seeds[2])
    runner = InteractionRunner(catalogue, retriever, public.onboarding_vector, public.categories,
                               simulator=simulator, observation=public, horizon=30,
                               reward_config=RewardConfig(**source['reward']),
                               exposure_config=EXPOSURES['hybrid'])
    losses, actions = [], Counter()
    while not runner.end_reason:
        state, decision, _ = runner.step_policy(model)
        action = decision.action
        actions[POOL_ORDER[action]] += 1
        current, reward = encode(state), runner.rewards[-1].scalar_reward
        if isinstance(model, DQN):
            following = None if runner.end_reason else encode(runner.state())
            loss = model.update(current, action, reward, following)
            if loss is not None:
                losses.append(loss)
        else:
            model.update(current, action, reward)
    require(len(runner.rewards) == horizon, 'Unexpected early termination in training')
    return {'mean_scalar': float(np.mean([r.scalar_reward for r in runner.rewards])),
            'mean_engagement': float(np.mean([r.engagement_reward for r in runner.rewards])),
            'loss': float(np.mean(losses)) if losses else None,
            'optimizer_updates': len(losses), 'action_counts': dict(actions),
            'epsilon': model.epsilon if isinstance(model, DQN) else None}


def train_job(job):
    folder, name, run, plan, matched = job
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(row[2] for row in plan)
    epsilon_steps = max(1, round(worker[4]['dqn']['epsilon_steps'] * total / FIXED_BUDGET))
    model = create_model(name, run, epsilon_steps)
    snapshots = {*MILESTONES, *matched.values()}
    checkpoint = folder / 'latest.pt'
    curve = []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        curve = saved['curve']
        require(saved['epsilon_steps'] == epsilon_steps and len(curve) <= len(plan),
                'Checkpoint schedule mismatch')
        model.restore(saved['learner'])
        torch.set_rng_state(saved['torch_rng'])
        require(all((r['configuration'], tuple(r['seeds']), r['length']) == assignment
                    for r, assignment in zip(curve, plan)),
                'Checkpoint history does not match the training plan')
        require(all((folder / f'episode-{i:04}.pt').exists() for i in snapshots if i <= len(curve)),
                'A completed milestone checkpoint is missing')
    transitions = curve[-1]['transitions'] if curve else 0
    for episode in range(len(curve)+1, len(plan)+1):
        index, seeds, horizon = plan[episode-1]
        row = train_episode(model, worker[2][index], seeds, horizon)
        transitions += horizon
        curve.append({'episode': episode, 'transitions': transitions, 'configuration': index,
                      'seeds': seeds, 'length': horizon, **row})
        if episode in snapshots or episode % CHECKPOINT_INTERVAL == 0:
            saved = {'learner': model.checkpoint(), 'curve': curve,
                     'epsilon_steps': epsilon_steps, 'torch_rng': torch.get_rng_state()}
            if episode in snapshots:
                atomic(folder / f'episode-{episode:04}.pt', lambda p: torch.save(saved, p))
            atomic(checkpoint, lambda p: torch.save(saved, p))
            print(f'{name} run {run}: {episode}/{len(plan)} episodes, {transitions} transitions', flush=True)
    table(folder / 'learning_curve.csv', curve)


def load_policy(name, run, checkpoint):
    if checkpoint is None:
        return None
    loaded = worker[5]
    key = name, run, checkpoint
    if key not in loaded:
        model = create_model(name, run)
        saved = torch.load(checkpoint, weights_only=True, map_location='cpu')['learner']
        if isinstance(model, DQN):
            model.online.load_state_dict(saved['online'])
        else:
            model.restore(saved)
        model.freeze()
        loaded[key] = model
    return loaded[key]


def evaluation_job(job):
    path, name, run, checkpoint, index, seed_pairs = job
    catalogue, retriever, _, configs, source, _ = worker
    rows = []
    for seeds in seed_pairs:
        model = load_policy(name, run, checkpoint)
        if model is None:
            model = policy_for(name, run, seeds)
        rows.append(evaluate_prefixes(catalogue, retriever, configs[index], source, model,
                                      index, seeds, LENGTHS))
    save_json(path, rows)


def read_shard(path, index, seeds):
    rows = read_json(path)
    require([tuple(r['seeds']) for r in rows] == seeds, f'Shard seed mismatch: {path}')
    for r in rows:
        require(r['index'] == index and len(set(r['served_ids'])) == len(r['served_ids']) == max(LENGTHS)
                and [step[0] for step in r['telemetry']] == list(range(1, max(LENGTHS)+1))
                and {int(k): v['outcomes']['impressions'] for k, v in r['prefixes'].items()}
                == {length: length for length in LENGTHS}, f'Incomplete evaluation shard: {path}')
    return rows


def paired(left, right):
    runs = sorted(left)
    if set(right) == {0}:
        right = dict.fromkeys(runs, right[0])
    require(set(right) == set(runs), 'Different replicate sets')
    profiles = sorted({key[0] for key in left[runs[0]]})
    metrics = tuple(next(iter(left[runs[0]].values())))
    scores = []
    for run in runs:
        require(left[run].keys() == right[run].keys(), 'Unmatched validation seeds')
        deltas = defaultdict(list)
        for key in left[run]:
            deltas[key[0]].append([left[run][key][metric] - right[run][key][metric] for metric in metrics])
        scores.append([np.mean(deltas[profile], axis=0) for profile in profiles])
    matrix = np.asarray(scores)
    rng = np.random.default_rng(5621)
    prof = rng.integers(len(profiles), size=(2000, len(profiles)))
    rep = rng.integers(len(runs), size=(2000, len(runs)))
    profile_ci = np.quantile(matrix.mean(axis=0)[prof].mean(axis=1), [.025, .975], axis=0)
    crossed = np.quantile(matrix[rep[:, :, None], prof[:, None, :]].mean(axis=(1, 2)), [.025, .975], axis=0)
    return [{'metric': key, 'delta': matrix[:, :, i].mean(), 'profile_lo': profile_ci[0, i],
             'profile_hi': profile_ci[1, i], 'crossed_lo': crossed[0, i], 'crossed_hi': crossed[1, i],
             **{f'run_{run}': matrix[j, :, i].mean() for j, run in enumerate(runs)}}
            for i, key in enumerate(metrics)]


def report(output, size, results, stages, conditions, budgets, models):
    folder = output / f'profiles-{size}'
    folder.mkdir(exist_ok=True)
    overall, comparisons = [], []
    for (length, label), runs in sorted(results.items()):
        rows = [row for run in runs.values() for row in run.values()]
        overall.append({'length': length, 'policy': label, 'episodes': len(rows),
                        **{key: np.mean([r[key] for r in rows]) for key in rows[0]}})
    pairs = [(f'{m}-variable', f'{m}-fixed') for m in models]
    for m in models:
        pairs.append((f'{m}-transition-matched', f'{m}-fixed'))
        pairs.extend((f'{m}-transition-matched-{n}', f'{m}-fixed-{n}') for n in MILESTONES[:-1])
    pairs += [(f'{m}-variable', ref) for m in models for ref in REFERENCES]
    pairs += [('FullLinUCB-variable', 'NoBehaviour-variable'),
              ('DQN-variable', 'FullLinUCB-variable'), ('DQN-variable', 'NoBehaviour-variable'),
              ('FullLinUCB-transition-matched', 'NoBehaviour-transition-matched'),
              ('DQN-transition-matched', 'FullLinUCB-transition-matched'),
              ('DQN-transition-matched', 'NoBehaviour-transition-matched')]
    for length in LENGTHS:
        for left, right in pairs:
            if (length, left) in results and (length, right) in results:
                comparisons.extend({'length': length, 'policy': left, 'reference': right, **row}
                                   for row in paired(results[length, left], results[length, right]))
    table(folder / 'metrics.csv', overall)
    table(folder / 'paired.csv', comparisons)
    table(folder / 'session_stages.csv', stages)
    table(folder / 'behavioural_conditions.csv', conditions)
    table(folder / 'transition_budgets.csv', budgets)
    lines = ['# Phase 6.2 · Variable-length learner development evaluation', '',
             f'{size} balanced development configurations with three matched seed pairs.',
             'Policies were frozen before evaluation. Session progress is elapsed impressions / 30 '
             'capped at one and does not depend on the planned session length.',
             'The 130-step rollout gives all shorter prefixes. Cumulative reward is undiscounted.',
             '', '## Mean outcomes', '',
             '| Length | Policy | Engagement | Scalar / step | Cumulative scalar | Hybrid sem / aff | Backend sem / aff |',
             '|---:|---|---:|---:|---:|---|---|']
    for row in overall:
        lines.append(f'| {row["length"]} | {row["policy"]} | {row["engagement"]:.5f} | '
                     f'{row["scalar"]:.5f} | {row["cumulative_scalar"]:.5f} | '
                     f'{row["hybrid_semantic"]:.5f} / {row["hybrid_affective"]:.5f} | '
                     f'{row["backend_semantic"]:.5f} / {row["backend_affective"]:.5f} |')
    lines.extend(['', '## Paired scalar reward differences', '',
                  '| Length | Policy | Reference | Difference | Profile 95% CI | Profile × replicate 95% CI | Runs 1 / 2 / 3 |',
                  '|---:|---|---|---:|---|---|---|'])
    for row in comparisons:
        if row['metric'] == 'scalar':
            lines.append(f'| {row["length"]} | {row["policy"]} | {row["reference"]} | {row["delta"]:+.5f} | '
                         f'[{row["profile_lo"]:+.5f}, {row["profile_hi"]:+.5f}] | '
                         f'[{row["crossed_lo"]:+.5f}, {row["crossed_hi"]:+.5f}] | '
                         f'{row["run_1"]:+.5f} / {row["run_2"]:+.5f} / {row["run_3"]:+.5f} |')
    lines.extend(['', 'Compare each variable model with its fixed-horizon counterpart at the closest '
                  'episode boundary to 92,160 transitions. Full-budget contrasts also change the amount '
                  'of training experience. The matched checkpoints control the approximate transition '
                  'count while session lengths, configurations seen and exploration elapsed may differ.',
                  'Use the paired Full versus NoBehaviour rows to assess the incremental feature bundle. '
                  'Use DQN versus both LinUCB variants at matched budgets and extended horizons to assess '
                  'the combined effect of architecture and learning method. These contrasts do not '
                  'isolate the effect of discounting.',
                  'Behavioural condition summaries are descriptive because policy choices affect '
                  'which histories qualify. Intervals cluster by profile and separately account for '
                  'three training replicates; the latter have limited precision.', '',
                  '- [Outcomes](metrics.csv) · [Paired metrics](paired.csv) · [Transition budgets](transition_budgets.csv)',
                  '- [Session-stage fatigue, reward and actions](session_stages.csv) · [Behavioural conditions](behavioural_conditions.csv)'])
    atomic(folder / 'PHASE6_2_ANALYSIS.md', lambda f: f.write_text('\n'.join(lines) + '\n'))


def summarize_stage(label, run, step_range, rows, condition=None):
    actions = Counter(row[1] for row in rows)
    trends = [row[3] for row in rows if row[3] is not None]
    return {'policy': label, 'run': run, 'first_step': step_range[0], 'last_step': step_range[1],
            **({'condition': condition} if condition else {}), 'observations': len(rows),
            'fatigue': np.mean([r[2] for r in rows]),
            'watch_trend': np.mean(trends) if trends else None,
            'pass_streak': np.mean([r[4] for r in rows]),
            'scalar': np.mean([r[6] for r in rows]),
            **{name: actions[i] / len(rows) for i, name in enumerate(POOL_ORDER)}}


def evaluate_all(pool, output, size, checkpoints, archived, source, indices, budgets, models):
    jobs, pending = [], []
    keys = defaultdict(list)
    for index, seeds in source['validation']:
        keys[index].append(tuple(seeds))
    for label, name, run, checkpoint in checkpoints:
        token = hash_file(checkpoint) if checkpoint is not None else 'reference'
        folder = output / 'evaluation' / f'{label}-run-{run}' / token
        folder.mkdir(parents=True, exist_ok=True)
        for index in indices:
            seeds = keys[index]
            path = folder / f'profile-{index:03}.json'
            if not path.exists():
                jobs.append((path, name, run, checkpoint, index, seeds))
            pending.append((label, name, run, index, seeds, path))

    if jobs:
        run_jobs(pool, evaluation_job, jobs, 'Phase 6.2 evaluation')
    results = defaultdict(lambda: defaultdict(dict))
    stage_rows = defaultdict(list)
    stage_ranges = list(zip((1, 11, 31, 61, 101), LENGTHS, strict=True))
    for label, name, run, index, seeds, path in pending:
        for row in read_shard(path, index, seeds):
            key = tuple(row['seeds'])
            for length in LENGTHS:
                prefix = row['prefixes'][str(length)]
                if length == 30 and (label.endswith('-fixed') or name in REFERENCES):
                    episodes, sampled = archived[name, run]
                    check_30(prefix, episodes[key], sampled.get(key), row['served_ids'], row['telemetry'])
                    prefix = episodes[key]
                values = prefix_metrics(prefix)
                results[length, label][run][key] = {**values, 'cumulative_scalar': length * values['scalar']}
            for start, end in stage_ranges:
                stage_rows[label, run, (start, end)].extend(row['telemetry'][start-1:end])
    stages, conditions = [], []
    for (label, run, span), rows in stage_rows.items():
        stages.append(summarize_stage(label, run, span, rows))
        for condition, subset in (
            ('declining_watch_ratio', [r for r in rows if r[3] is not None and r[3] < 0]),
            ('two_or_more_consecutive_passes', [r for r in rows if r[4] >= 2]),
        ):
            if subset:
                conditions.append(summarize_stage(label, run, span, subset, condition))
    report(output, size, results, stages, conditions, budgets, models)


def execute(args):
    source, validation, fixed, archived = archive_controls(ARCHIVE, ABLATION)
    catalogue = load_local_database()
    require(catalogue_hash(catalogue) == source['fingerprints']['catalogue'], 'Catalogue changed')
    require(str(torch.__version__) == source['torch'] and np.__version__ == source['numpy'],
            'Numerical library versions differ from the archive')
    training = read_json(ARCHIVE / 'splits.json')['training']
    require(len(training) == len({tuple(row) for row in training}) == MILESTONES[-1],
            'Invalid training split')
    require(not ({tuple(row) for row in training} & {tuple(row) for row in validation}),
            'Training and validation overlap')
    plans, matched = schedules(source)
    blocks = balanced_blocks(validation)
    manifest = {'source': source_hash(), 'archive': hash_file(ARCHIVE / 'manifest.json'),
                'ablation': hash_file(ABLATION / 'manifest.json'), 'catalogue': catalogue_hash(catalogue),
                'numpy': np.__version__, 'torch': str(torch.__version__),
                'milestones': MILESTONES, 'lengths': LENGTHS, 'progress_scale': 30,
                'checkpoint_every': CHECKPOINT_INTERVAL, 'plans': plans,
                'dqn_epsilon_steps_by_run': [round(source['dqn']['epsilon_steps'] *
                                                   sum(row[2] for row in plan) / FIXED_BUDGET)
                                             for plan in plans],
                'transition_matched_episodes': matched, 'validation_blocks': blocks,
                'fixed_models': {f'{name}:{run}': hash_file(path) for (name, run), path in fixed.items()}}
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        require(encoded(read_json(manifest_path)) == encoded(manifest), 'Resume manifest differs')
    else:
        require(not any(p.name != '.lock' for p in args.output.iterdir()), 'Choose a fresh output directory')
        save_json(manifest_path, manifest)
    # Start the three compute-heavier DQN jobs first, leaving a worker for LinUCB.
    jobs, checkpoints, budgets = [], [], []
    for name in ('DQN', 'FullLinUCB', 'NoBehaviour'):
        if name not in args.models:
            continue
        for run, (plan, boundaries) in enumerate(zip(plans, matched, strict=True), start=1):
            boundary = boundaries[MILESTONES[-1]]
            folder = args.output / 'training' / name / f'run-{run}'
            jobs.append((folder, name, run, plan, boundaries))
            checkpoints.extend([
                (f'{name}-variable', name, run, folder / f'episode-{MILESTONES[-1]:04}.pt'),
                (f'{name}-transition-matched', name, run, folder / f'episode-{boundary:04}.pt'),
                (f'{name}-fixed', name, run, fixed[name, run]),
            ])
            for milestone in MILESTONES:
                count = sum(row[2] for row in plan[:milestone])
                budgets.append({'policy': name, 'run': run, 'variable_episodes': milestone,
                                'variable_transitions': count, 'comparison': 'same_episode_count',
                                'fixed_reference_transitions': milestone * 30})
                matched_episode = boundaries[milestone]
                budgets.append({'policy': name, 'run': run, 'variable_episodes': matched_episode,
                                'variable_transitions': sum(row[2] for row in plan[:matched_episode]),
                                'comparison': 'nearest_transition_count',
                                'fixed_reference_transitions': milestone * 30})
                if args.intermediate_comparisons and milestone != MILESTONES[-1]:
                    archived_model = 'LinUCB' if name == 'FullLinUCB' else name
                    fixed_path = (
                        ABLATION / f'run-{run}' / name / f'episodes-{milestone:04}' / f'{name}.pt'
                        if name == 'NoBehaviour' else
                        ARCHIVE / f'run-{run}' / f'{archived_model}-{milestone:04}' / f'{archived_model}.pt'
                    )
                    checkpoints.extend([
                        (f'{name}-transition-matched-{milestone}', name, run,
                         folder / f'episode-{matched_episode:04}.pt'),
                        (f'{name}-fixed-{milestone}', name, run, fixed_path),
                    ])
    checkpoints += [(name, name, 0, None) for name in REFERENCES]
    train_configs = [configuration(row) for row in training]
    val_configs = [configuration(row) for row in validation]
    indices = [index for block in blocks[:args.eval_profiles//64] for index in block]
    catalogue = replace(catalogue, id_to_row=dict(catalogue.id_to_row))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                             initializer=init_worker,
                             initargs=(catalogue, train_configs, val_configs, source, fixed)) as pool:
        run_jobs(pool, train_job, jobs, 'Phase 6.2 training')
        evaluate_all(pool, args.output, args.eval_profiles, checkpoints, archived, source, indices, budgets, args.models)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=LOCAL / 'phase62_development')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--eval-profiles', type=int, choices=(128, 256, 512), default=128)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--intermediate-comparisons', action='store_true',
                        help='Also evaluate transition-matched pairs at all four earlier archived budgets')
    args = parser.parse_args()
    if args.workers < 1 or any(os.environ.get(name) != '1' for name in
                               ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')):
        parser.error('Use positive --workers and set numerical thread limits to one')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another launcher holds this output directory')
        execute(args)


if __name__ == '__main__':
    main()
