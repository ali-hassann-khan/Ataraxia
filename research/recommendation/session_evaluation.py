"""Frozen, development-only variable horizon evaluation with reusable profile shards."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import csv
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from .ablation import AblatedLinUCB
from .ablation_artifacts import (
    NEW_SELECTOR, OLD_SELECTOR, PHASE6_FILES, catalogue_hash, hash_file, read_json, source_hash, require,
)
from .ablation_experiment import run_jobs
from .adaptive import AdaptiveThresholds, DiversityGreedy, RuleAdaptive
from .adaptive_demo import EXPOSURES
from .catalogue import load_local_database
from .factorial import AXES, arm_factory, configuration, encoded
from .four_pools import FourPoolRetriever, POOL_ORDER
from .learn_experiment import ROOT, save_json
from .evaluate import summarize_rewards
from .learn_factorial import validation_specs
from .learning import DQN, DQNConfig, LinUCB, LinUCBConfig
from .observable_state import ObservableSession
from .reward import RewardConfig
from .runner import InteractionRunner
from .simulator import SyntheticSimulator

LOCAL = Path('research/recommendation/local')
LENGTHS = (10, 30, 60, 100)
ARMS = ('FullLinUCB', 'NoBehaviour', 'NoFatigueRecovery', 'Uniform', 'RuleAdaptive', 'DQN')
SHARED = ('Uniform', 'RuleAdaptive')


def balanced_blocks(rows):
    # Recover the relabelled coordinates used to construct the Phase 4/5 validation block.
    rng = np.random.default_rng(5510)
    labels = [rng.permutation(4) for _ in AXES]
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        x, y, z = (int(labels[i][row[i]]) for i in (3, 4, 5))
        key = ((x >> 1) ^ (y & 1), (y >> 1) ^ (x & 1), (z >> 1) ^ (x & 1))
        groups[key].append(index)
    blocks = [groups[key] for key in sorted(groups)]
    require(len(blocks)==8 and all(len(block)==64 for block in blocks), 'Invalid validation block')
    for block in blocks:
        require(all(Counter(rows[i][axis] for i in block)==dict.fromkeys(range(4),16)
                    for axis in range(6)), 'Unbalanced validation block')
    return [blocks[i] for i in np.random.default_rng(5611).permutation(8)]


def archived_source_hash(*, phase45):
    """Reconstruct the historical fingerprint without editing archived code."""
    digest = sha256()
    for folder in (ROOT/'research/recommendation', ROOT/'backend/user_state'):
        for path in sorted(folder.rglob('*.py')):
            relative = path.relative_to(ROOT)
            if ({'tests', 'local'} & set(relative.parts)
                    or relative.as_posix() in ('research/recommendation/session_evaluation.py',
                                               'research/recommendation/variable_length_experiment.py')
                    or (phase45 and path.name in PHASE6_FILES)):
                continue
            data = path.read_bytes()
            if relative.as_posix() == 'research/recommendation/learning.py' and phase45:
                require(data.count(NEW_SELECTOR)==1, 'Archived LinUCB source cannot be reconstructed')
                data = data.replace(NEW_SELECTOR, OLD_SELECTOR, 1)
            if relative.as_posix() == 'research/recommendation/evaluate.py':
                # One editor-added space on an otherwise empty line is semantically inert.
                data = data.replace(b'import numpy as np\n \nfrom .catalogue',
                                    b'import numpy as np\n\nfrom .catalogue', 1)
            digest.update(str(relative).encode())
            digest.update(data)
    return digest.hexdigest()


def archive_controls(archive, ablation):
    source, phase6 = read_json(archive/'manifest.json'), read_json(ablation/'manifest.json')
    require(archived_source_hash(phase45=True)==source['fingerprints']['source'],
            'Phase 4/5 archived source fingerprint mismatch')
    require(archived_source_hash(phase45=False)==phase6['source_sha256'],
            'Phase 6 archived source fingerprint mismatch')
    old = phase6['verified_archive']
    require(phase6['mode']=='development' and old['manifest']==sha256(encoded(source).encode()).hexdigest(),
            'Archive manifests disagree')
    require(phase6['validation']==source['validation'] and phase6['reward']==source['reward']
            and phase6['exposure']==source['exposures'] and phase6['linucb']==source['linucb'],
            'Archive evaluation settings disagree')
    require(encoded(source['exposures'])==encoded({key:asdict(value) for key,value in EXPOSURES.items()}),
            'Current exposure settings differ')
    split = read_json(archive/'splits.json')
    require(source['split_hash']==sha256(encoded(split).encode()).hexdigest(), 'Split hash mismatch')
    profiles = split['validation']
    require(len(profiles) == len({tuple(row) for row in profiles}) == 512,
            'Expected 512 unique development configurations')
    require(encoded(source['validation']) == encoded(validation_specs(512, 3)),
            'Expected the original three matched validation seed pairs per configuration')
    models = {}
    caches = {}
    for policy in ARMS:
        for run in ((0,) if policy in SHARED else (1,2,3)):
            if policy in SHARED:
                folder = archive/'baselines'
            elif policy in ('FullLinUCB','DQN'):
                name = 'LinUCB' if policy=='FullLinUCB' else policy
                folder = archive/f'run-{run}'/f'{name}-3072'/'evaluation'
                models[policy,run] = folder.parent/f'{name}.pt'
            else:
                folder = ablation/f'run-{run}'/policy/'episodes-3072'/'evaluation'
                models[policy,run] = folder.parent/f'{policy}.pt'
            rows, samples = {}, {}
            model_hash = hash_file(models[policy,run]) if (policy,run) in models else None
            if policy=='FullLinUCB':
                require(model_hash==old['checkpoints'][f'run-{run}/LinUCB-3072'], 'Full checkpoint changed')
            paths=sorted(folder.glob('shard-*.json'))
            require(len(paths)==32,'Incomplete archived evaluation')
            for path in paths:
                shard=read_json(path)
                key=shard['key']['key']
                if policy in SHARED:
                    require(hash_file(path)==old['evaluation']['baseline'][path.name], 'Baseline shard changed')
                elif policy=='FullLinUCB':
                    require(hash_file(path)==old['evaluation'][f'run-{run}/LinUCB-3072'][path.name],
                            'Full LinUCB shard changed')
                if model_hash:
                    require(key.get('checkpoint',key.get('checkpoint_sha256'))==model_hash,
                            'Model and archived validation differ')
                name='LinUCB' if policy=='FullLinUCB' else policy
                for row in shard['episodes']:
                    if row['policy']!=name:
                        continue
                    seeds=tuple(row['seeds'])
                    require(seeds not in rows and row['outcomes']['impressions']==30, 'Invalid 30-step episode')
                    rows[seeds]=row
                for row in shard['sampled_decisions']:
                    if row['policy']==name:
                        samples.setdefault(tuple(row['seeds']),[]).append(row)
            require(set(rows)=={tuple(seeds) for _,seeds in source['validation']}, 'Missing archived episode keys')
            caches[policy,run]=(rows,samples)
    return source, profiles, models, caches


def init_worker(catalogue, configs, source, models):
    global worker
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    worker = catalogue, FourPoolRetriever(catalogue), configs, source, models, {}
    # Inference only. No model or optimizer update paths are used.


def policy_for(name, run, seeds):
    _,_,_,source,models,loaded = worker
    if name=='Uniform':
        return arm_factory({'policy_prefix':730000})(*seeds[:2])['Uniform']
    if name=='RuleAdaptive':
        return RuleAdaptive(AdaptiveThresholds(**source['rule']['thresholds']),
                            DiversityGreedy(**source['rule']['balance']))
    key=name,run
    if key not in loaded:
        config=LinUCBConfig(**source['linucb'])
        if name=='DQN':
            model=DQN(DQNConfig(**source['dqn']),source['model_seeds'][run-1])
        elif name=='FullLinUCB':
            model=LinUCB(config)
        else:
            model=AblatedLinUCB(name,config)
        saved=torch.load(models[key],map_location='cpu',weights_only=True)['learner']
        if name=='DQN':
            model.online.load_state_dict(saved['online'])
        else:
            model.restore(saved)
        model.freeze()
        loaded[key]=model
    return loaded[key]


def telemetry(observables, action, step, reward):
    return [step,action,observables.fatigue_risk,observables.watch_ratio_trend,
            observables.consecutive_passes,observables.recent_mean_watch_ratio, reward]


def prefix_outcome(feedback, rewards, backend_costs):
    reward = summarize_rewards(rewards)
    return {
        'outcomes': {'impressions': len(feedback), 'like_observations': sum(f.liked is not None for f in feedback),
                     'mean_watch_ratio': sum(f.watch_ratio for f in feedback)/len(feedback),
                     'watch_seconds': sum(f.watch_duration for f in feedback),
                     'completions': sum(f.completed for f in feedback), 'likes': sum(bool(f.liked) for f in feedback),
                     'passes': sum(f.immediate_pass for f in feedback), 'reward': reward},
        'measured_exposure': {'backend': np.mean(backend_costs, axis=0).tolist(),
                              'hybrid': [reward[k]['mean'] for k in ('semantic_cost', 'affective_cost')]},
    }


def evaluate(name, run, index, seeds):
    catalogue, retriever, configs, source, _, _ = worker
    return evaluate_prefixes(catalogue, retriever, configs[index], source, policy_for(name, run, seeds),
                             index, seeds, LENGTHS)


def evaluate_prefixes(catalogue, retriever, config, source, model, index, seeds, lengths):
    sim = SyntheticSimulator(catalogue, replace(config, horizon=max(lengths)))
    public = sim.reset(*seeds[:2], quality_seed=seeds[2])
    runner = InteractionRunner(catalogue, retriever, public.onboarding_vector, public.categories,
                               simulator=sim, observation=public, horizon=30,
                               reward_config=RewardConfig(**source['reward']), exposure_config=EXPOSURES['hybrid'])
    backend = ObservableSession(catalogue, exposure_config=EXPOSURES['backend'])
    costs, steps, ids = [], [], []
    counts = Counter()
    prefixes = {}
    while not runner.end_reason:
        state, decision, (feedback, _) = runner.step_policy(model)
        cost = backend.snapshot((decision.video_id,)).candidates[0]
        costs.append((cost.semantic_saturation, cost.affective_saturation))
        steps.append(telemetry(state.observables, decision.action, state.step, runner.rewards[-1].scalar_reward))
        counts[POOL_ORDER[decision.action]] += 1
        ids.append(decision.video_id)
        backend.record(feedback)
        if len(ids) in lengths:
            prefixes[str(len(ids))] = {**prefix_outcome(runner.feedback, runner.rewards, costs),
                                       'action_counts': dict(counts)}
    require(len(ids)==max(lengths), 'Session ended before the requested evaluation horizon')
    return {'seeds': seeds, 'index': index, 'telemetry': steps, 'served_ids': ids, 'prefixes': prefixes}


def run_shard(job):
    path, name, run, specs = job
    if not path.exists():
        save_json(path, [evaluate(name, run, index, seeds) for index, seeds in specs])


def check_30(prefix, archived, sampled, ids, telemetry_rows):
    require(prefix['action_counts']==archived['action_counts']
            and all(abs(metrics(prefix)[key]-value)<1e-10 for key,value in metrics(archived).items())
            and all(abs(prefix['outcomes'][key]-archived['outcomes'][key])<1e-8 for key in
                    ('watch_seconds','completions','likes','passes','like_observations')),
            '30-step prefix differs from archived outcomes')
    if sampled:
        sampled = sorted(sampled, key=lambda row: row['step'])
        require(len(sampled)==30 and ids[:30]==[row['decision']['video_id'] for row in sampled]
                and [row[1] for row in telemetry_rows[:30]]==[row['decision']['action'] for row in sampled],
                '30-step prefix differs from archived decisions')


def metrics(row):
    o=row['outcomes']
    count = o['impressions']
    return {'engagement':o['reward']['engagement_reward']['mean'],'scalar':o['reward']['scalar_reward']['mean'],
            'watch_ratio':o['mean_watch_ratio'],
            'watch_seconds_per_impression': o['watch_seconds'] / count,
            'completion_rate': o['completions'] / count,
            'like_rate': o['likes'] / o['like_observations'],
            'pass_rate': o['passes'] / count,
            **{f'{definition}_{axis}':cost for definition, vector in row['measured_exposure'].items()
               for axis,cost in zip(('semantic','affective'),vector)}}


def means(rows):
    records=list(map(metrics,rows))
    return {key:float(np.mean([row[key] for row in records])) for key in records[0]}


def table(path, rows):
    if rows:
        with path.open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def matched(full_runs, ablated_runs, levels):
    groups={'all':lambda row:True,'high_drift':lambda row:levels[row['seeds'][0]-700000][3]==3,
            'high_repetition':lambda row:levels[row['seeds'][0]-700000][2]==3}
    output=[]
    for name, include in groups.items():
        pairs=[[(left[key],right[key]) for key in sorted(left) if include(left[key])]
               for left,right in zip(full_runs,ablated_runs,strict=True)]
        if not pairs[0]:
            continue
        # Pair three seeds within each profile, and preserve the run dimension.
        samples=[]
        for run_pairs in pairs:
            profiles=defaultdict(list)
            for left,right in run_pairs:
                a,b=metrics(left),metrics(right)
                profiles[left['seeds'][0]].append([a[k]-b[k] for k in a])
            samples.append([np.mean(v,axis=0) for v in profiles.values()])
        data=np.asarray(samples)
        rng=np.random.default_rng(5612)
        n=data.shape[1]
        profiles=rng.integers(0,n,size=(2000,n))
        runs=rng.integers(0,len(data),size=(2000,len(data)))
        conditional=data.mean(axis=0)[profiles].mean(axis=1)
        crossed=data[runs[:,:,None],profiles[:,None,:]].mean(axis=(1,2))
        for i,key in enumerate(metrics(pairs[0][0][0])):
            lo,hi=np.quantile(conditional[:,i],[.025,.975])
            clo,chi=np.quantile(crossed[:,i],[.025,.975])
            output.append({'group':name,'metric':key,'profiles':n,'delta':data[:,:,i].mean(),
                           'profile_lo':lo,'profile_hi':hi,'crossed_lo':clo,'crossed_hi':chi,
                           **{f'run_{r+1}':data[r,:,i].mean() for r in range(len(data))}})
    return output


def report(output, size, results, levels):
    folder=output/f'profiles-{size}'
    folder.mkdir(exist_ok=True)
    overall, paired, stages, associations, by_step=[],[],[],[],[]
    for length in LENGTHS:
        for name in ARMS:
            runs=results[length,name]
            overall.append({'length':length,'policy':name,'episodes':sum(map(len,runs)),
                            **means(row for run in runs for row in run.values())})
            grouped=defaultdict(list)
            step_groups=defaultdict(list)
            for run in runs:
                for row in run.values():
                    for item in row.get('telemetry',()):
                        step_groups[item[0]].append(item)
                        step=item[0]
                        stage='1–10' if step<=10 else '11–30' if step<=30 else '31–60' if step<=60 else '61–100'
                        grouped[stage].append(item)
            for step, items in sorted(step_groups.items()):
                trends=[r[3] for r in items if r[3] is not None]
                by_step.append({'length':length,'policy':name,'step':step,'steps':len(items),
                                'fatigue':float(np.mean([r[2] for r in items])),
                                'watch_trend':float(np.mean(trends)) if trends else None,
                                'pass_streak':float(np.mean([r[4] for r in items]))})
            for stage,items in grouped.items():
                counts=Counter(row[1] for row in items)
                trends=[row[3] for row in items if row[3] is not None]
                stages.append({'length':length,'policy':name,'stage':stage,'steps':len(items),
                               'telemetry_scope':'all',
                               'fatigue':np.mean([r[2] for r in items]),
                               'watch_trend':np.mean(trends) if trends else None,
                               'mean_pass_streak':np.mean([r[4] for r in items]),
                               'two_or_more_passes':np.mean([r[4]>=2 for r in items]),
                               **{action: counts[i]/len(items) for i,action in enumerate(POOL_ORDER)}})
                for group, selected in (
                    ('declining', [r for r in items if r[3] is not None and r[3]<0]),
                    ('nondeclining', [r for r in items if r[3] is not None and r[3]>=0]),
                    ('two_or_more_passes', [r for r in items if r[4]>=2]),
                    ('fewer_than_two_passes', [r for r in items if r[4]<2]),
                ):
                    if selected:
                        actions=Counter(r[1] for r in selected)
                        associations.append({'length':length,'policy':name,'stage':stage,'group':group,
                                             'steps':len(selected),'mean_next_scalar':np.mean([r[6] for r in selected]),
                                             **{action:actions[i]/len(selected) for i,action in enumerate(POOL_ORDER)}})
        paired.extend({'length':length,**row} for row in matched(
            results[length,'FullLinUCB'],results[length,'NoBehaviour'],levels))
    table(folder/'metrics.csv',overall)
    table(folder/'paired_full_minus_no_behaviour.csv',paired)
    table(folder/'session_stages.csv',stages)
    table(folder/'fatigue_and_behaviour_by_step.csv',by_step)
    table(folder/'observable_associations.csv',associations)
    lines=['# Phase 6.1 · Variable-length validation','',
           f'{size} nested development configurations, three matched seed pairs, and three frozen learner replicates. '
           'Uniform and RuleAdaptive are shared references.', '',
           'Progress is elapsed impressions / 30 capped at one. The planned endpoint is never a policy input. '
           'At decision 31 and later progress is pinned at one. These states and the longer histories are outside '
           'the 30-step training regime, so changed performance cannot by itself establish improved feature utility.', '',
           'Each scenario is rolled out once to 100. Shorter horizons are exact prefixes under the fixed progress '
           'clock, matched step-level RNG and frozen policies. All 30-step outcomes are compared against archived '
           'outcomes and the archived rows are reused. Selected IDs and actions are also checked when archived '
           'step detail exists. Stage telemetry is available for every requested scenario at every horizon.', '',
           '| Horizon | Policy | Engagement | Scalar | Hybrid sem / aff | Backend sem / aff |',
           '|---:|---|---:|---:|---|---|']
    for r in overall:
        lines.append(f'| {r["length"]} | {r["policy"]} | {r["engagement"]:.5f} | {r["scalar"]:.5f} | '
                     f'{r["hybrid_semantic"]:.5f} / {r["hybrid_affective"]:.5f} | '
                     f'{r["backend_semantic"]:.5f} / {r["backend_affective"]:.5f} |')
    lines+=['','| Horizon | Group | Full − NoBehaviour scalar | Profile 95% | Profile × run 95% |',
            '|---:|---|---:|---|---|']
    for r in paired:
        if r['metric']=='scalar':
            lines.append(f'| {r["length"]} | {r["group"]} | {r["delta"]:+.5f} | '
                         f'[{r["profile_lo"]:+.5f}, {r["profile_hi"]:+.5f}] | '
                         f'[{r["crossed_lo"]:+.5f}, {r["crossed_hi"]:+.5f}] |')
    lines+=['','High drift and high repetition select the highest archived factor level. Intervals are descriptive '
            'profile-paired bootstraps, with a separate crossed profile/run interval. See the paired CSV for all metrics.',
            '', 'The observable associations table stratifies by pre-decision trend and pass streak, but the policy '
            'influences who enters those strata. These are descriptive findings; the matched profile contrasts are '
            'the policy comparisons. Prefix and extended-stage effects also reflect a different mixture of later states.',
            '', '- [Overall outcomes](metrics.csv) · [Paired effects](paired_full_minus_no_behaviour.csv)',
            '- [Fatigue and behaviour progression](fatigue_and_behaviour_by_step.csv) · [Stage actions](session_stages.csv)',
            f'- [Decline and pass-streak associations](observable_associations.csv) · [30-step verification](../replay_30_{size}.json)']
    path=folder/'PHASE6_1_ANALYSIS.md'
    path.write_text('\n'.join(lines)+'\n')
    print(path,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-profiles',type=int,choices=(64,128,256,512),default=128)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',type=Path,default=LOCAL/'phase61_development')
    args=parser.parse_args()
    if args.workers<1 or any(os.environ.get(k)!='1' for k in
                             ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')):
        parser.error('Set all three numerical thread limits to 1 and use positive --workers')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running'
    lock.mkdir()
    try:
        execute(args)
    finally:
        lock.rmdir()


def execute(args):
    source, levels, models, caches=archive_controls(LOCAL/'phase45_factorial_development',LOCAL/'phase6_development')
    catalogue=load_local_database()
    require(catalogue_hash(catalogue)==source['fingerprints']['catalogue'],'Catalogue changed')
    require(str(torch.__version__)==source['torch'] and np.__version__==source['numpy'],
            'Numerical library versions differ from archive')
    blocks=balanced_blocks(levels)
    configs=[configuration(row) for row in levels]
    manifest={'schema':2,'source':source_hash(),'archive_manifest':sha256(encoded(source).encode()).hexdigest(),
              'phase6_manifest':hash_file(LOCAL/'phase6_development/manifest.json'),
              'models':{f'{name}:{run}':hash_file(path) for (name,run),path in models.items()},
              'lengths':LENGTHS,'progress_scale':30,'blocks':blocks}
    path=args.output/'manifest.json'
    if path.exists():
        require(encoded(read_json(path))==encoded(manifest),'Resume requires the same source and artifacts')
    else:
        require(not any(p.name!='.running' for p in args.output.iterdir()), 'Choose a fresh output directory')
        save_json(path,manifest)
    profiles = [index for block in blocks[:args.eval_profiles//64] for index in block]
    matched_specs = {index: [] for index in profiles}
    for index, seeds in source['validation']:
        if index in matched_specs:
            matched_specs[index].append((index, tuple(seeds)))
    jobs = []
    requested = {}
    for name, run in caches:
        folder = args.output/'trajectories-100'/f'{name}-run-{run}'
        folder.mkdir(parents=True, exist_ok=True)
        requested[name,run] = []
        for index in profiles:
            path = folder/f'profile-{index:03}.json'
            specs = tuple(matched_specs[index])
            requested[name,run].append((path, specs))
            if not path.exists():
                jobs.append((path, name, run, specs))
    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                                 initializer=init_worker,
                                 initargs=(replace(catalogue, id_to_row=dict(catalogue.id_to_row)), configs, source, models)) as pool:
            run_jobs(pool, run_shard, jobs, 'Variable-length validation')

    results = defaultdict(list)
    audit = []
    for (name,run), (archived,samples) in caches.items():
        lengths = {length: {} for length in LENGTHS}
        detailed_matches = 0
        for path, specs in requested[name,run]:
            contents = read_json(path)
            require([tuple(row['seeds']) for row in contents]==[seeds for _,seeds in specs],
                    f'Invalid cached scenario: {path}')
            for row, (index,seeds) in zip(contents,specs,strict=True):
                require(row['index']==index and len(row['served_ids'])==len(set(row['served_ids']))==100
                        and len(row['telemetry'])==100 and set(row['prefixes'])==set(map(str,LENGTHS)),
                        f'Invalid cached trajectory: {path}')
                check_30(row['prefixes']['30'], archived[seeds], samples.get(seeds),
                         row['served_ids'], row['telemetry'])
                detailed_matches += seeds in samples
                for length in LENGTHS:
                    prefix = row['prefixes'][str(length)]
                    require(prefix['outcomes']['impressions']==length, f'Invalid prefix {length}: {path}')
                    lengths[length][seeds] = {
                        **(archived[seeds] if length==30 else prefix), 'seeds': seeds,
                        'telemetry': row['telemetry'][:length],
                    }
        for length, rows in lengths.items():
            results[length,name].append(rows)
        audit.append({'policy':name,'run':run,'matched_outcomes':len(lengths[30]),
                      'matched_detailed_trajectories':detailed_matches})
    save_json(args.output/f'replay_30_{args.eval_profiles}.json',audit)
    report(args.output,args.eval_profiles,results,levels)


if __name__=='__main__':
    main()
