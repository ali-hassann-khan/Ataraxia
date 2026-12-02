"""Run the one-time frozen Phase 6.2 held-out evaluation from local artifacts."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import fcntl
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from .ablation_artifacts import catalogue_hash, hash_file, read_json, require, source_hash
from .ablation_experiment import run_jobs
from .adaptive_demo import EXPOSURES
from .catalogue import load_local_database
from .factorial import configuration, encoded
from .learn_experiment import ROOT, atomic, save_json
from .session_evaluation import LOCAL, metrics, table
from .variable_length_experiment import (
    ARCHIVE, LENGTHS, MODELS, evaluation_job, init_worker, paired, read_shard,
)

DEVELOPMENT = LOCAL / 'phase62_development'
OUTPUT = LOCAL / 'phase62_heldout'
FREEZE = ROOT / 'research/recommendation/FINAL_POLICY_FREEZE.json'
PRIMARY = 'NoBehaviour'
EPISODES = 3072
RUNS = (1, 2, 3)
THREAD_LIMITS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def checkpoint(name, run):
    return DEVELOPMENT / 'training' / name / f'run-{run}' / f'episode-{EPISODES:04}.pt'


def development_source_hash():
    digest = sha256()
    for directory in (ROOT / 'research/recommendation', ROOT / 'backend/user_state'):
        for path in sorted(directory.rglob('*.py')):
            relative = path.relative_to(ROOT)
            if path.resolve() == Path(__file__).resolve() or {'tests', 'local'} & set(relative.parts):
                continue
            digest.update(str(relative).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def freeze_spec():
    source = read_json(ARCHIVE / 'manifest.json')
    development = read_json(DEVELOPMENT / 'manifest.json')
    require(development_source_hash() == development['source'], 'Phase 6.2 source fingerprint mismatch')
    require(hash_file(ARCHIVE / 'manifest.json') == development['archive'],
            'Phase 4/5 manifest differs from Phase 6.2 provenance')
    require(source['fingerprints']['catalogue'] == development['catalogue'], 'Catalogue provenance differs')
    require(development['progress_scale'] == 30 and tuple(development['lengths']) == LENGTHS
            and development['milestones'][-1] == EPISODES, 'Unexpected Phase 6.2 protocol')
    require(encoded(source['exposures']) == encoded({k: asdict(v) for k, v in EXPOSURES.items()}),
            'Unexpected exposure configuration')
    models = {}
    for name in MODELS:
        models[name] = {}
        for run in RUNS:
            path = checkpoint(name, run)
            digest = hash_file(path)
            require((DEVELOPMENT / 'evaluation' / f'{name}-variable-run-{run}' / digest).is_dir(),
                    f'Checkpoint did not supply the completed development comparison: {path}')
            models[name][str(run)] = {'path': str(path), 'sha256': digest,
                                      'transitions': sum(row[2] for row in development['plans'][run-1])}
    reserved = source['held_out']
    return {
        'schema': 1, 'primary': PRIMARY, 'serving_replicate': 1, 'checkpoints': models,
        'checkpoint_rule': 'final 3072 episodes for each architecture and each replicate; no ranking or ensemble',
        'source': source_hash(), 'phase62_manifest': hash_file(DEVELOPMENT / 'manifest.json'),
        'phase45_manifest': development['archive'], 'split_hash': source['split_hash'],
        'catalogue': development['catalogue'], 'reward': source['reward'], 'exposures': source['exposures'],
        'linucb': source['linucb'], 'dqn': source['dqn'],
        'dqn_epsilon_steps_by_run': development['dqn_epsilon_steps_by_run'],
        'model_seeds': source['model_seeds'], 'numpy': development['numpy'], 'torch': development['torch'],
        'split': 'held_out', 'profiles': 512, 'lengths': LENGTHS, 'progress_scale': 30,
        'profile_seed_start': reserved['reserved_profile_start'],
        'environment_seeds': reserved['reserved_environment'], 'quality_seeds': reserved['reserved_quality'],
        'primary_endpoint': 'mean per-impression scalar reward at 130 interactions',
        'secondary_endpoints': ['scalar reward at shorter horizons', 'engagement', 'watch and feedback outcomes',
                                'both exposure definitions', 'undiscounted cumulative scalar reward',
                                'action frequencies', 'session-stage fatigue and behaviour'],
        'inference': 'Paired differences by profile, matched seeds averaged within profile, 2000 bootstrap draws. '
                     'Report profile-only and profile-by-replicate intervals. Secondary comparisons are descriptive.',
    }


def scenarios(spec):
    archive = read_json(ARCHIVE / 'splits.json')
    require(sha256(encoded(archive).encode()).hexdigest() == spec['split_hash'], 'Split hash mismatch')
    rows = archive['held_out']
    sets = [set(map(tuple, archive[name])) for name in ('training', 'validation', 'held_out')]
    require([len(group) for group in sets] == [3072, 512, 512] and len(set.union(*sets)) == 4096
            and len(rows) == spec['profiles'], 'Factorial split coverage or isolation failed')
    pairs = list(zip(spec['environment_seeds'], spec['quality_seeds'], strict=True))
    require(len(pairs) == 3 and all(len(set(axis)) == 3 for axis in zip(*pairs)), 'Invalid matched seed pairs')
    specs = [[(spec['profile_seed_start'] + index, env, quality) for env, quality in pairs]
             for index in range(len(rows))]
    source = read_json(ARCHIVE / 'manifest.json')
    used = [seed for _, seed in source['validation']]
    used.extend(seed for _, run_seeds in source['train_plans'] for seed in run_seeds)
    for channel in range(3):
        require(not ({seed[channel] for seed in used} &
                     {seed[channel] for group in specs for seed in group}), 'Held-out seed namespace overlaps')
    return [configuration(row) for row in rows], specs, source


def report(records, spec):
    results, stages = defaultdict(lambda: defaultdict(dict)), defaultdict(list)
    actions = defaultdict(Counter)
    for name, run, index, seeds, path in records:
        for row in read_shard(path, index, seeds):
            for length in LENGTHS:
                prefix = row['prefixes'][str(length)]
                values = metrics(prefix)
                results[length, name][run][tuple(row['seeds'])] = {
                    **values, 'cumulative_scalar': length * values['scalar'],
                }
                actions[length, name, run].update(prefix['action_counts'])
            start = 1
            for end in LENGTHS:
                for step in row['telemetry'][start-1:end]:
                    stages[name, run, start, end].append(step[2:])
                start = end + 1
    overall, contrasts = [], []
    for length in LENGTHS:
        for name in MODELS:
            by_run = results[length, name]
            for run, group in [(0, [v for r in RUNS for v in by_run[r].values()]),
                               *((r, list(by_run[r].values())) for r in RUNS)]:
                overall.append({'length': length, 'policy': name, 'run': run, 'episodes': len(group),
                                **{k: np.mean([v[k] for v in group]) for k in group[0]}})
            if name != PRIMARY:
                contrasts.extend({'length': length, 'policy': PRIMARY, 'reference': name, **row}
                                 for row in paired(results[length, PRIMARY], by_run))
    table(OUTPUT / 'metrics.csv', overall)
    table(OUTPUT / 'paired.csv', contrasts)
    table(OUTPUT / 'actions.csv', [{'length': length, 'policy': name, 'run': run,
                                    'action': action, 'count': n, 'fraction': n / sum(counts.values())}
                                   for (length, name, run), counts in actions.items() for action, n in counts.items()])
    stage_rows = []
    for (name, run, start, end), steps in stages.items():
        trends = [step[1] for step in steps if step[1] is not None]
        stage_rows.append({'policy': name, 'run': run, 'first_step': start, 'last_step': end,
                           'fatigue': np.mean([step[0] for step in steps]),
                           'watch_trend': np.mean(trends) if trends else None,
                           'pass_streak': np.mean([step[2] for step in steps]),
                           'scalar': np.mean([step[4] for step in steps])})
    table(OUTPUT / 'session_stages.csv', stage_rows)
    lines = ['# Frozen held-out evaluation', '',
             f'{spec["profiles"]} configurations, three matched environment/quality pairs, and three frozen replicates.',
             'Primary endpoint is mean scalar reward per impression at 130 interactions. '
             'Intervals account for both profiles and replicates. Secondary comparisons are descriptive.', '',
             '| Interactions | Policy | Engagement | Scalar | Cumulative scalar |',
             '|---:|---|---:|---:|---:|']
    for row in overall:
        if row['run'] == 0:
            lines.append(f'| {row["length"]} | {row["policy"]} | {row["engagement"]:.5f} | '
                         f'{row["scalar"]:.5f} | {row["cumulative_scalar"]:.5f} |')
    lines.extend(['', '| Interactions | NoBehaviour minus | Scalar difference | 95% CI |',
                  '|---:|---|---:|---|'])
    for row in contrasts:
        if row['metric'] == 'scalar':
            lines.append(f'| {row["length"]} | {row["reference"]} | {row["delta"]:+.5f} | '
                         f'[{row["crossed_lo"]:+.5f}, {row["crossed_hi"]:+.5f}] |')
    lines.extend(['', '[Outcomes and exposure](metrics.csv) · [Paired effects](paired.csv) · '
                  '[Actions](actions.csv) · [Session stages](session_stages.csv)'])
    atomic(OUTPUT / 'HELDOUT_ANALYSIS.md', lambda path: path.write_text('\n'.join(lines) + '\n'))


def execute(spec, workers):
    require(str(torch.__version__) == spec['torch'] and np.__version__ == spec['numpy'],
            'Numerical library versions differ from the freeze')
    catalogue = load_local_database()
    require(catalogue_hash(catalogue) == spec['catalogue'], 'Catalogue fingerprint changed')
    configs, specs, source = scenarios(spec)
    jobs, records = [], []
    for name in MODELS:
        for run in RUNS:
            folder = OUTPUT / 'trajectories' / f'{name}-run-{run}'
            folder.mkdir(parents=True, exist_ok=True)
            for i, seeds in enumerate(specs):
                path = folder / f'profile-{i:03}.json'
                records.append((name, run, i, seeds, path))
                if not path.exists():
                    jobs.append((path, name, run, checkpoint(name, run), i, seeds))
    if jobs:
        catalogue = replace(catalogue, id_to_row=dict(catalogue.id_to_row))
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                 initializer=init_worker,
                                 initargs=(catalogue, [], configs, source, {})) as pool:
            run_jobs(pool, evaluation_job, jobs, 'Frozen held-out evaluation')
    report(records, spec)
    save_json(OUTPUT / 'COMPLETE.json', {'freeze_sha256': hash_file(FREEZE),
                                        'trajectories': len(records) * 3,
                                        'report_sha256': hash_file(OUTPUT / 'HELDOUT_ANALYSIS.md')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze-only', action='store_true')
    mode.add_argument('--run-frozen', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.freeze_only:
        require(not OUTPUT.exists(), 'Held-out directory already exists')
        spec = freeze_spec()
        with FREEZE.open('x') as file:
            json.dump(spec, file, sort_keys=True, indent=2, allow_nan=False)
            file.write('\n')
        print(f'Model selection frozen in {FREEZE}')
        return
    if args.workers < 1 or any(os.environ.get(key) != '1' for key in THREAD_LIMITS):
        parser.error('Set all numerical thread limits to one and use positive --workers')
    spec = read_json(FREEZE)
    require(encoded(spec) == encoded(freeze_spec()), 'Frozen specification no longer matches local artifacts')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUTPUT / 'COMPLETE.json').exists():
            print(f'Held-out evaluation is sealed. See {OUTPUT / "HELDOUT_ANALYSIS.md"}')
            return
        manifest = OUTPUT / 'manifest.json'
        provenance = {'freeze_sha256': hash_file(FREEZE), 'spec': spec}
        if manifest.exists():
            require(read_json(manifest) == provenance, 'Output belongs to a different freeze')
        else:
            require(not any(p.name != '.lock' for p in OUTPUT.iterdir()), 'Unrecognized held-out output')
            save_json(manifest, provenance)
        execute(spec, args.workers)


if __name__ == '__main__':
    main()
