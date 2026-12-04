"""Generate standalone Phase 6 comparative tables, paired contrasts and plots."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from .ablation import REMOVED
from .four_pools import POOL_ORDER
from .learn_experiment import metrics, save_json
from .learn_factorial import arm_summary, paired_runs
from .learning_report import chart


def table(path, records):
    if not records:
        return
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def profile_data(episodes):
    profiles = defaultdict(list)
    for seed, row in episodes.items():
        profiles[seed[0]].append(metrics(row))
    return {profile: {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
            for profile, rows in profiles.items()}


def outcome_tables(output, outcomes, axes, assignments):
    comparisons, overall, factor, profiles = [], [], [], []
    reference = outcomes['FullLinUCB']
    pooled = {}
    full_by_run = list(map(profile_data, reference))
    full_mean = {profile: {key: float(np.mean([run[profile][key] for run in full_by_run]))
                           for key in row} for profile,row in full_by_run[0].items()}
    for name, runs in outcomes.items():
        pooled[name] = arm_summary(runs)
        for key, mean in pooled[name]['means'].items():
            overall.append({'variant': name, 'metric': key, 'mean': mean, 'runs': len(runs),
                            'run_sd': float(np.std([r[key] for r in pooled[name]['run_means']], ddof=1))
                                      if len(runs)>1 else None})
        if name != 'FullLinUCB':
            stats = paired_runs(runs if len(runs)>1 else runs * len(reference), reference)
            for key, row in stats['metrics'].items():
                p = row['profile_ci95'] or (None, None)
                c = row['crossed_ci95'] or (None, None)
                run_deltas = [r[key] for r in stats['run_deltas']]
                comparisons.append({'variant': name, 'metric': key, 'delta_vs_full': row['delta'],
                                    'profiles': stats['profiles'], 'runs': stats['runs'],
                                    'profile_low': p[0], 'profile_high': p[1],
                                    'crossed_low': c[0], 'crossed_high': c[1],
                                    'run_sd': row['run_sd'],
                                    **{f'run_{i+1}_delta': run_deltas[i] if i<len(run_deltas) else None
                                       for i in range(3)}})

        for run, episodes in enumerate(runs, 1):
            data = profile_data(episodes)
            full = full_by_run[run-1] if len(runs)>1 else full_mean
            for profile, row in data.items():
                levels = assignments[profile-700000]
                profiles.append({'variant': name, 'run': run if len(runs)>1 else 0, 'profile': profile,
                                 **{axis: level for axis,level in zip(axes,levels)}, **row,
                                 **{f'{key}_delta_vs_full': value-full[profile][key] for key,value in row.items()}})
            for index, (axis, levels) in enumerate(axes.items()):
                for level, value in enumerate(levels):
                    subset = [profile for profile in data if assignments[profile-700000][index]==level]
                    if not subset:
                        continue
                    for metric in next(iter(data.values())):
                        factor.append({'variant': name, 'run': run if len(runs)>1 else 0,
                                       'axis': axis, 'level': level, 'value': str(value), 'profiles': len(subset),
                                       'metric': metric, 'mean': np.mean([data[p][metric] for p in subset]),
                                       'delta_vs_full': np.mean([data[p][metric]-full[p][metric] for p in subset])})
    table(output/'overall.csv', overall)
    table(output/'paired_vs_full.csv', comparisons)
    table(output/'factor_levels.csv', factor)
    table(output/'profile_metrics.csv', profiles)
    return pooled, comparisons, factor


def action_tables(output, outcomes, targets):
    actions, mixtures = [], []
    for name, runs in outcomes.items():
        for run, episodes in enumerate(runs, 1):
            chosen, available, expected = Counter(), Counter(), Counter()
            impressions = fallback = sample_n = zero_mass = 0
            for row in episodes.values():
                chosen.update(row['action_counts'])
                steps = row['outcomes']['impressions']
                impressions += steps
                fallback += row['fallback_steps']
                if 'action_availability' in row:
                    available.update(row['action_availability'])
                    sample_n += steps
                elif 'sampled_action_availability' in row:
                    available.update(row['sampled_action_availability'])
                    sample_n += steps
                if 'mixture' in row:
                    expected.update(row['mixture']['expected_counts'])
                    zero_mass += row['mixture']['uniform_fallbacks']
            for index, action in enumerate(POOL_ORDER):
                realized = chosen[action]/impressions
                actions.append({'variant': name, 'run': run if len(runs)>1 else 0, 'action': action,
                                'selected': chosen[action], 'impressions': impressions,'selected_share': realized,
                                'available': available[action] if sample_n else None, 'availability_denominator': sample_n,
                                'availability_scope': 'full' if sample_n==impressions else 'archived sample',
                                'fallback_steps': fallback})
                if name=='MatchedMixture':
                    target, masked = targets[run-1][index], expected[action]/impressions
                    mixtures.append({'run': run, 'action': action, 'training_target': target,
                                     'mask_adjusted_expectation': masked, 'realized': realized,
                                     'mask_shift': masked-target, 'realization_minus_expectation': realized-masked,
                                     'uniform_fallbacks': zero_mass})
    table(output/'actions.csv', actions)
    table(output/'mixture.csv', mixtures)
    return mixtures


def learning_tables(output, checkpoints, curves):
    milestone, coverage, history = [], [], []
    for row in checkpoints:
        info = {'variant': row['variant'], 'run': row['run'], 'budget': row['budget']}
        milestone.append({**info, **row['validation_subset']})
        t = row['training']
        for action in POOL_ORDER:
            coverage.append({**info, 'action': action, 'selected': t['actions'].get(action,0),
                             'available': t['availability'].get(action,0), 'steps': t['transitions']})
    for key, curve in curves.items():
        variant, run = key.rsplit(' ',1)
        for row in curve:
            history.append({'variant': variant, 'run': run, 'episode': row['episode'],
                            'scalar': row['mean_reward'], 'engagement': row['mean_engagement'],
                            **{f'chosen_{action}': row['action_counts'].get(action,0) for action in POOL_ORDER},
                            **{f'available_{action}': row['action_availability'].get(action,0) for action in POOL_ORDER}})
    table(output/'checkpoint_validation.csv', milestone)
    table(output/'training_coverage.csv', coverage)
    table(output/'training_curve.csv', history)
    for variant in REMOVED:
        selected = []
        for name in ('FullLinUCB', variant):
            by_budget = defaultdict(list)
            for row in milestone:
                if row['variant']==name:
                    by_budget[row['budget']].append(row['scalar_reward'])
            if by_budget:
                selected.append((name, [(budget, float(np.mean(values))) for budget, values in by_budget.items()]))
        chart(output/f'{variant}_validation.svg', f'{variant} · matched frozen checkpoint validation',
              'Training episodes', 'Mean scalar reward', selected)
        training_series = []
        for key, curve in curves.items():
            if key.startswith(variant+' '):
                values = [r['mean_reward'] for r in curve]
                training_series.append((key.rsplit(' ',1)[1],
                    [(i+1,float(np.mean(values[max(0,i-19):i+1])))
                     for i in range(len(values))]))
        chart(output/f'{variant}_training.svg', f'{variant} · training scalar (20-episode window)',
              'Training episodes', 'Mean scalar reward', training_series)


def render(output: Path, outcomes, checkpoints, curves, axes, assignments, targets, timing, smoke):
    summary, paired, factor = outcome_tables(output, outcomes, axes, assignments)
    mixtures = action_tables(output, outcomes, targets)
    learning_tables(output, checkpoints, curves)
    save_json(output/'summary.json', {'mode': 'smoke' if smoke else 'development',
                                     'metrics': summary, 'timing': timing})
    lines = ['# Phase 6 · Context and feature ablation', '',
             'This smoke verifies plumbing only. Archived Full LinUCB had 3,072 training episodes; '
             'the smoke ablations had four. Do not compare their scores as a controlled result.'
             if smoke else 'All ablations and Full LinUCB use the same 3,072 training configurations and '
             '512 validation configurations, with matches by replicate and seed. The mixture draws '''
             'from each Full LinUCB training action histogram and does not learn from validation.', '',
             '| Variant | Watch ratio | Seconds / episode | Completion / Like / pass | Hybrid sem / aff | Backend sem / aff | Engagement | Scalar |',
             '|---|---:|---:|---|---|---|---:|---:|']
    for name,row in summary.items():
        m = row['means']
        lines.append(f'| {name} | {m["watch_ratio"]:.3f} | {m["watch_seconds"]:.1f} | '
                     f'{m["completion_rate"]:.1%} / {m["like_rate"]:.1%} / {m["pass_rate"]:.1%} | '
                     f'{m["hybrid_semantic"]:.3f} / {m["hybrid_affective"]:.3f} | '
                     f'{m["backend_semantic"]:.3f} / {m["backend_affective"]:.3f} | '
                     f'{m["engagement_reward"]:.3f} | {m["scalar_reward"]:.3f} |')
    lines += ['', '## Paired scalar differences against Full LinUCB', '',
              'Bootstrap intervals condition on the matched seeds. The profile interval resamples profiles '
              'after averaging seed differences. The crossed interval also resamples the three training runs. '
              'The baseline rows compare one shared baseline to the average Full LinUCB trajectory metrics. '
              'Repeating the same baseline in the calculation preserves its match to each Full LinUCB run. '
              'It does not multiply the baseline sample size.', '',
              '| Variant | Delta | Profile 95% | Profile × run 95% | Run deltas |',
              '|---|---:|---|---|---|']
    for row in paired:
        if row['metric'] != 'scalar_reward':
            continue
        def interval(prefix):
            lo, hi = row[f'{prefix}_low'], row[f'{prefix}_high']
            return f'[{lo:+.4f}, {hi:+.4f}]' if lo is not None else '—'
        values = [row[f'run_{i}_delta'] for i in range(1,4)]
        run_text = ' / '.join(f'{val:+.4f}' for val in values if val is not None) if row['runs']>1 else 'shared control'
        lines.append(f'| {row["variant"]} | {row["delta_vs_full"]:+.4f} | {interval("profile")} | '
                     f'{interval("crossed")} | {run_text} |')
    lines += ['', '## What each contrast tests', '']
    labels = {
        'ContextFree': 'Context beyond learned action averages',
        'MatchedMixture': 'Context beyond the aggregate training action probabilities under masks',
        'NoFatigueRecovery': 'The two explicit fatigue/risk and recovery-need heuristics',
        'NoBehaviour': 'Recent feedback summaries and their availability flags',
        'NoExposure': 'Direct exposure observability with unchanged exposure penalties in reward',
    }
    for name,label in labels.items():
        row = next(r for r in paired if r['variant']==name and r['metric']=='scalar_reward')
        delta = row['delta_vs_full']
        low, high = row['crossed_low'], row['crossed_high']
        verdict = ('lower under this ablation' if high is not None and high<0 else
                   'higher under this ablation' if low is not None and low>0 else 'uncertain at this sample size')
        lines.append(f'- **{name}** — {label}. Scalar change {delta:+.4f}, {verdict}.')
    if not smoke:
        lines += ['', '### Behavioural factor variation', '',
                  'Scalar deltas below are means across runs within each factor level. '
                  'The extrema are exploratory and do not establish subgroup effects.', '',
                  '| Variant | Lowest across all marginal levels | Highest across all marginal levels |',
                  '|---|---|---|']
        for name in labels:
            groups = defaultdict(list)
            for row in factor:
                if row['variant']==name and row['metric']=='scalar_reward':
                    groups[row['axis'], row['value']].append(row['delta_vs_full'])
            means = [(float(np.mean(values)), axis, level) for (axis,level),values in groups.items()]
            lo, hi = min(means), max(means)
            lines.append(f'| {name} | {lo[1]} {lo[2]} ({lo[0]:+.4f}) | {hi[1]} {hi[2]} ({hi[0]:+.4f}) |')

    lines += ['', 'Correlated and indirect signals remain. LTM/STM and candidate relevance can '
              'encode behavioural history. Recovery membership includes item suitability. Behaviour can '
              'be indirectly reflected in fatigue. NoExposure still learns from exposure-sensitive reward. '
              'These are policy-level interventions, not causal attributions to individual input columns.',
              '', '## Mixture deviations', '', '| Run | Action | Training target | Mask expectation | Realized | Mask shift | Draw residual |',
              '|---|---|---:|---:|---:|---:|---:|']
    for row in mixtures:
        lines.append(f'| {row["run"]} | {row["action"]} | {row["training_target"]:.3f} | '
                     f'{row["mask_adjusted_expectation"]:.3f} | {row["realized"]:.3f} | '
                     f'{row["mask_shift"]:+.3f} | {row["realization_minus_expectation"]:+.3f} |')
    lines += ['', 'Mask expectation averages the renormalized probabilities on the observed mixture '
              'trajectory. The residual also reflects sampling. These are descriptive, since the '
              'actions influence later masks. Archived availability is sampled; newly evaluated masks '
              'are counted at every step. The separate denominators are in the action CSV.',
              '', '## Artifacts', '', '- [Overall metrics](overall.csv) · [Paired effects and intervals](paired_vs_full.csv)',
              '- [All six factorial axes by run](factor_levels.csv) · [Per-profile metrics](profile_metrics.csv)',
              '- [Actions and availability](actions.csv) · [Mixture decomposition](mixture.csv)',
              '- [Checkpoint validation](checkpoint_validation.csv) · [Training curve](training_curve.csv) · [Arm coverage](training_coverage.csv)']
    for name in REMOVED:
        lines.append(f'- {name} [frozen checkpoint curve]({name}_validation.svg) · [training curve]({name}_training.svg)')
    lines += ['', 'Invocation seconds — ' + ', '.join(f'{name} {value:.1f}' for name,value in timing.items()
                                                       if name.endswith('_seconds')),
              f'Peak parent RSS {timing["peak_rss_bytes"]/2**20:.0f} MiB.', '',
              'Development simulator evidence only. Held-out configurations and Stage 5B final were not evaluated.']
    temp = output/'PHASE6_ABLATION_ANALYSIS.md.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(output/'PHASE6_ABLATION_ANALYSIS.md')
