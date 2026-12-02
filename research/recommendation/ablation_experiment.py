"""Resumable Phase 6 development ablations on the verified Phase 4/5 protocol."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import torch

from .ablation import AblatedLinUCB, MatchedMixture, REMOVED, FEATURES
from .ablation_artifacts import hash_file, read_json, require, source_hash, verify_archive
from .adaptive_demo import EXPOSURES, episode
from .catalogue import load_local_database
from .factorial import configuration, encoded
from .four_pools import FourPoolRetriever, POOL_ORDER
from .learn_experiment import ROOT, checkpoint_train, save_json, train_episode
from .learn_factorial import arm_summary, mean_metrics, training_stats, validate_shards
from .learning import LinUCBConfig
from .reward import RewardConfig

MIXTURE = 'MatchedMixture'
VARIANTS = tuple(REMOVED) + (MIXTURE,)
ARCHIVE = Path('research/recommendation/local/phase45_factorial_development')


def mixture_seed(run, seeds):
    profile, environment, _ = seeds
    return ((900000 + run) << 64) | (profile << 32) | environment


def measure_episode(catalogue, retriever, policy, seeds, config, log, reward):
    availability = [0]*4
    expected = [0.]*4
    uniform_fallbacks = 0

    def record(row):
        nonlocal uniform_fallbacks
        mask = row['availability']
        for i, enabled in enumerate(mask):
            availability[i] += enabled
        if isinstance(policy, MatchedMixture):
            probabilities, fallback = policy.probabilities(mask)
            uniform_fallbacks += fallback
            for i, probability in enumerate(probabilities):
                expected[i] += float(probability)
        if log:
            log(row)

    result = episode(catalogue, retriever, policy, seeds, config, 'hybrid', record, reward_config=reward)
    result['action_availability'] = dict(zip(POOL_ORDER, availability))
    if isinstance(policy, MatchedMixture):
        result['mixture'] = {'expected_counts': dict(zip(POOL_ORDER, expected)),
                             'uniform_fallbacks': uniform_fallbacks}
    return result


def filter_episodes(rows, specs):
    expected = {seeds for _, seeds in specs}
    require(expected <= rows.keys(), 'Requested validation scenarios missing')
    return {seeds: rows[seeds] for seeds in sorted(expected)}


def check_output(output, metadata):
    path = output / 'manifest.json'
    serialized = encoded(metadata)
    if path.exists():
        require(encoded(read_json(path)) == serialized, 'Resume manifest differs. Use a fresh output directory.')
    else:
        require(all(file.name == '.running' for file in output.iterdir()), 'Use a fresh output directory')
        save_json(path, metadata)
    return sha256(serialized.encode()).hexdigest()


@dataclass(frozen=True)
class TrainingJob:
    folder: Path
    name: str
    milestones: tuple[int, ...]
    seed_plan: tuple[tuple[int, int, int], ...]
    order: tuple[int, ...]
    checkpoint_every: int


@dataclass(frozen=True)
class EvaluationJob:
    folder: Path
    run: int
    name: str
    specs: tuple
    checkpoint: Path | None
    key: dict
    target: tuple[float, ...] | None = None


def init_worker(catalogue, training_config, val_configs, config, reward):
    global _worker_data
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _worker_data = catalogue, FourPoolRetriever(catalogue), training_config, val_configs, config, reward


def train_job(job):
    catalogue, retriever, training_config, _, config, reward = _worker_data
    agent = AblatedLinUCB(job.name, config)
    config_index = dict(zip(job.seed_plan, job.order, strict=True))
    working = job.folder/'latest'
    working.mkdir(parents=True, exist_ok=True)

    def train(model, seeds):
        return train_episode(catalogue, retriever, model, training_config[config_index[seeds]], seeds, reward)

    for index, budget in enumerate(job.milestones):
        stage = job.folder/f'episodes-{budget:04}'
        stage.mkdir(exist_ok=True)
        checkpoint = stage/f'{job.name}.pt'
        if checkpoint.exists():
            continue
        latest = working/f'{job.name}.pt'
        if not latest.exists() and index:
            latest.hardlink_to(job.folder/f'episodes-{job.milestones[index-1]:04}'/f'{job.name}.pt')
        checkpoint_train(working, job.name, agent, job.seed_plan[:budget], train, job.checkpoint_every,
                         on_checkpoint=lambda rows: print(
                             f'{job.folder.parent.name} {job.name}: {len(rows)}/{budget} episodes', flush=True))
        checkpoint.hardlink_to(latest)


def evaluation_policy(job, config):
    if job.checkpoint is not None:
        model = AblatedLinUCB(job.name, config)
        saved = torch.load(job.checkpoint, map_location='cpu', weights_only=True)
        model.restore(saved['learner'])
        model.freeze()
        return lambda _: {job.name: model}
    return lambda seeds: {job.name: MatchedMixture(job.target, mixture_seed(job.run, seeds))}


def evaluation_job(job):
    catalogue, retriever, _, val_configs, config, reward = _worker_data

    def evaluate(policy, seeds, cfg, log):
        return measure_episode(catalogue, retriever, policy, seeds, cfg, log, reward)

    validate_shards(job.folder, job.specs, val_configs, 16, job.key, evaluation_policy(job, config), evaluate)


def shard_specs(specs):
    groups = defaultdict(list)
    for row in specs:
        groups[row[0] // 16].append(row)
    return {shard: tuple(rows) for shard, rows in sorted(groups.items())}


def run_jobs(pool, function, jobs, label):
    futures = [pool.submit(function, job) for job in jobs]
    try:
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index == len(futures) or index % 16 == 0:
                print(f'{label}: {index}/{len(futures)} tasks complete', flush=True)
    except BaseException:
        for future in futures:
            future.cancel()
        raise


def read_evaluation(job, configs):
    for shard in shard_specs(job.specs):
        require((job.folder/f'shard-{shard:03}.json').is_file(), 'Evaluation worker did not publish shard')

    def missing(*args):
        raise ValueError('Completed evaluation shard disappeared')

    # Reuse the legacy cache validator and combine episodes in canonical order.
    return validate_shards(job.folder, job.specs, configs, 16, job.key,
                           lambda _: {job.name: None}, missing)[job.name]


def execute(args, catalogue, retriever, archive):
    source, split, identity, baselines, full, full_early, full_curves, targets = archive
    smoke = args.mode == 'smoke'
    milestones = (2, 4) if smoke else tuple(source['milestones'])
    validation = [(index, tuple(seeds)) for index, seeds in source['validation']
                  if not smoke or (index < 2 and seeds[1] == 710000)]
    intermediate = validation if smoke else [(index, tuple(seeds)) for index,seeds in source['intermediate']]
    reward = RewardConfig(**source['reward'])
    config = LinUCBConfig(**source['linucb'])
    training_config = [configuration(row) for row in split['training']]
    val_configs = [configuration(row) for row in split['validation']]
    metadata = {'schema': 1, 'mode': args.mode, 'source_sha256': source_hash(),
                'archive': str(args.archive.resolve()), 'verified_archive': identity,
                'training_plans': [(order[:milestones[-1]], seeds[:milestones[-1]])
                                   for order,seeds in source['train_plans']],
                'validation': validation, 'intermediate': intermediate, 'milestones': milestones,
                'archive_split_sha256': source['split_hash'], 'reward': asdict(reward),
                'exposure': {name: asdict(value) for name,value in EXPOSURES.items()},
                'linucb': asdict(config),
                'features': {name: [feature for feature in FEATURES if feature not in removed]
                             for name,removed in REMOVED.items()},
                'mixture_targets': targets, 'mixture_rng': 'namespace 900000 + run, profile, environment, then step',
                'pool_order': POOL_ORDER, 'checkpoint_every': args.checkpoint_every}
    archive_key = check_output(args.output, metadata)
    if (args.output/'PHASE6_ABLATION_ANALYSIS.md').exists():
        print(f'Experiment already complete: {args.output}', flush=True)
        return

    outcomes = {'FullLinUCB': [filter_episodes(rows, validation) for rows in full],
                **{name: [filter_episodes(rows, validation)] for name, rows in baselines.items()},
                **{name: [] for name in VARIANTS}}
    curves = {}
    checkpoint_rows = []
    jobs = []
    for run, (order, seeds) in enumerate(metadata['training_plans'], 1):
        for name in REMOVED:
            jobs.append(TrainingJob(args.output/f'run-{run}'/name, name, milestones,
                                    tuple(map(tuple, seeds)), tuple(order), args.checkpoint_every))
    evaluation = []
    started = perf_counter()
    # Spawn avoids forking an initialized PyTorch/Accelerate runtime on macOS.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker,
                             initargs=(replace(catalogue, id_to_row=dict(catalogue.id_to_row)),
                                       training_config, val_configs, config, reward)) as pool:
        run_jobs(pool, train_job, jobs, 'Training')
        training_seconds = perf_counter() - started
        for run in range(1, len(targets)+1):
            run_folder = args.output/f'run-{run}'
            for name in REMOVED:
                for budget in milestones:
                    stage = run_folder/name/f'episodes-{budget:04}'
                    checkpoint = stage/f'{name}.pt'
                    evaluation.append((budget, EvaluationJob(
                        stage/'evaluation', run, name, tuple(validation if budget == milestones[-1] else intermediate),
                        checkpoint, {'manifest': archive_key, 'checkpoint': hash_file(checkpoint)})))
            target = targets[run-1]
            evaluation.append((None, EvaluationJob(
                run_folder/MIXTURE/'evaluation', run, MIXTURE, tuple(validation), None,
                {'manifest': archive_key, 'target': target}, target)))
        tasks = [replace(job, specs=specs)
                 for _, job in evaluation for specs in shard_specs(job.specs).values()]
        evaluation_started = perf_counter()
        run_jobs(pool, evaluation_job, tasks, 'Evaluation')
        evaluation_seconds = perf_counter() - evaluation_started

    for run, historical in enumerate(full_early, 1):
        if not smoke:
            curves[f'FullLinUCB {run}'] = full_curves[run-1]
            for budget, rows in historical.items():
                checkpoint_rows.append({'variant': 'FullLinUCB', 'run': run, 'budget': budget,
                                        'validation_subset': mean_metrics(rows),
                                        'training': training_stats(full_curves[run-1][:budget])})
    for budget, job in evaluation:
        scores = read_evaluation(job, val_configs)
        if budget is None or budget == milestones[-1]:
            outcomes[job.name].append(scores)
        if budget is not None:
            curve = torch.load(job.checkpoint, map_location='cpu', weights_only=True)['curve']
            declared = metadata['training_plans'][job.run-1][1]
            require([list(row['seeds']) for row in curve] == declared[:budget], 'Checkpoint seed history differs')
            if budget == milestones[-1]:
                curves[f'{job.name} {job.run}'] = curve
            row = {'budget': budget, 'training': training_stats(curve),
                   'validation_subset': mean_metrics(filter_episodes(scores, intermediate))}
            save_json(job.folder.parent/'summary.json', row)
            checkpoint_rows.append({'variant': job.name, 'run': job.run, **row})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing = {'training_seconds': training_seconds, 'evaluation_seconds': evaluation_seconds,
              'elapsed_seconds': perf_counter()-started, 'workers': args.workers,
              'peak_rss_bytes': peak if sys.platform=='darwin' else peak*1024}
    from .ablation_report import render
    render(args.output, outcomes, checkpoint_rows, curves, source['axes'],
           split['validation'], targets, timing, smoke)
    print(f'Phase 6 report: {args.output / "PHASE6_ABLATION_ANALYSIS.md"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke','development'), default='development')
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint-every', type=int, default=32)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error('--checkpoint-every must be positive')
    if args.workers < 1:
        parser.error('--workers must be positive')
    threads = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
    if any(os.environ.get(key) != '1' for key in threads):
        parser.error('Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 before launching')
    archive, output = args.archive.resolve(), args.output.resolve()
    if output.is_relative_to(archive) or archive.is_relative_to(output):
        parser.error('Use a separate output directory outside the archived experiment')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    subprocess.run([sys.executable, '-B', '-m', 'unittest',
                    'research.recommendation.tests.test_ablation'], cwd=ROOT, check=True)
    catalogue = load_local_database()
    retriever = FourPoolRetriever(catalogue)
    archived = verify_archive(args.archive, catalogue, retriever.config)
    print('Verified archived controls and three training histories', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / '.running'
    lock.mkdir()
    try:
        execute(args, catalogue, retriever, archived)
    finally:
        lock.rmdir()


if __name__ == '__main__':
    main()
