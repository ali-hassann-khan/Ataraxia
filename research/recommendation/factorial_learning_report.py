"""Milestone curves and matched validation report for the factorial experiment."""
from collections import defaultdict

from .learning_report import chart


def rolling_series(curves, metric):
    series = []
    for name, history in curves.items():
        points = []
        for i, row in enumerate(history):
            values = [point[metric] for point in history[max(0, i-19):i+1] if point[metric] is not None]
            if values:
                points.append((row['episode'], sum(values) / len(values)))
        if points:
            series.append((name, points))
    return series


def render(output, result, curves, validation_episodes, runs):
    series = defaultdict(list)
    for row in result['milestones']:
        name = f'{row["algorithm"]} {row["run"]}'
        series[name].append((row['episodes'], row['early_metrics']['scalar_reward']))
    chart(output / 'checkpoint_validation.svg', 'Fixed validation subset by checkpoint',
          'Training episodes', 'Mean scalar reward', list(series.items()))
    chart(output / 'training_reward.svg', 'Training reward (20-episode rolling mean)',
          'Training episodes', 'Mean scalar reward', rolling_series(curves, 'mean_reward'))
    chart(output / 'dqn_loss.svg', 'DQN loss (20-episode rolling mean)', 'Training episodes',
          'Mean Huber loss', rolling_series(curves, 'mean_td_loss'))
    lines = [
        '# Factorial learning validation', '',
        f'{validation_episodes} matched validation episodes per policy and run. Learner means average {runs} runs. '
        'Baseline episodes are reused across runs. No held-out episodes are evaluated.', '',
        '| Policy | Watch ratio | Watch seconds / episode | Complete | Like | Pass | Hybrid sem / aff | Backend sem / aff | Engagement | Scalar |',
        '|---|---:|---:|---:|---:|---:|---|---|---:|---:|',
    ]
    arms = {**result['baselines'], **result['learners']}
    for name, row in arms.items():
        m = row['means']
        lines.append(f'| {name} | {m["watch_ratio"]:.3f} | {m["watch_seconds"]:.1f} | '
                     f'{m["completion_rate"]:.1%} | {m["like_rate"]:.1%} | {m["pass_rate"]:.1%} | '
                     f'{m["hybrid_semantic"]:.3f} / {m["hybrid_affective"]:.3f} | '
                     f'{m["backend_semantic"]:.3f} / {m["backend_affective"]:.3f} | '
                     f'{m["engagement_reward"]:.3f} | {m["scalar_reward"]:.3f} |')
    lines += ['', '| Policy | Final actions | Fallback steps |', '|---|---|---:|']
    for name, row in arms.items():
        counts = ', '.join(f'{key} {n}' for key, n in row['actions'].items())
        lines.append(f'| {name} | {counts} | {row["fallback_steps"]} / {row["impressions"]} |')
    lines += ['', '## Paired differences', '',
              'Intervals resample profiles after averaging matched seeds within profile. The crossed '
              'interval also resamples runs. Run uncertainty is imprecise with three runs. All intervals '
              'condition on the selected validation seed pairs. Small smoke samples omit intervals.', '',
              '| Comparison | Metric | Mean difference | Profile 95% | Profile × run 95% | Run SD |',
              '|---|---|---:|---|---|---:|']
    for name, row in result['paired'].items():
        for metric in ('watch_ratio', 'engagement_reward', 'hybrid_semantic', 'hybrid_affective',
                       'backend_semantic', 'backend_affective', 'scalar_reward'):
            entry = row['metrics'][metric]
            interval = lambda pair: '[{:+.3f}, {:+.3f}]'.format(*pair) if pair is not None else '—'
            sd = f'{entry["run_sd"]:.3f}' if entry['run_sd'] is not None else '—'
            lines.append(f'| {name} | {metric} | {entry["delta"]:+.3f} | {interval(entry["profile_ci95"])} | '
                         f'{interval(entry["crossed_ci95"])} | {sd} |')
    lines += ['', '## Training coverage', '',
              'Counts give selected actions out of steps where each action was available. '
              'The fixed-subset plot tracks checkpoint performance on the same validation profiles.', '',
              '| Learner / run | Training episodes | Chosen / available by action | Optimizer updates |',
              '|---|---:|---|---:|']
    for row in result['milestones']:
        values = row['training']
        coverage = ', '.join(f'{key} {values["actions"].get(key, 0)}/{n}'
                             for key, n in values['availability'].items())
        lines.append(f'| {row["algorithm"]} {row["run"]} | {row["episodes"]} | {coverage} | '
                     f'{values["optimizer_updates"]} |')
    lines += ['', f'This invocation took {result["elapsed_seconds"]:.1f}s, with '
              f'{result["training_seconds"]:.1f}s training and {result["validation_seconds"]:.1f}s validation. '
              f'Peak process RSS was {result["peak_rss_bytes"] / 2**20:.0f} MiB.', '',
              '- [Checkpoint validation](checkpoint_validation.svg)',
              '- [Training rewards](training_reward.svg)']
    if (output / 'dqn_loss.svg').exists():
        lines.append('- [DQN training loss](dqn_loss.svg)')
    temporary = output / 'report.md.tmp'
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(output / 'report.md')
