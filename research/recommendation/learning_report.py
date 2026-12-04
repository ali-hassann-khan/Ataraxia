"""Write dependency-free SVG plots and a readable matched evaluation report."""
from html import escape


def chart(path, title, xlabel, ylabel, series, *, scatter=False):
    colors = ('#17649b', '#ad4b24', '#247a50', '#82529b', '#8c6a16')
    points = [point for _, values in series for point in values]
    if not points:
        return
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    width, height = 800, 480

    def xy(x, y):
        return (78 + 640 * (x - xmin) / (xmax - xmin or 1),
                415 - 330 * (y - ymin) / (ymax - ymin or 1))

    def label(x, y, value):
        return f'<text x="{x}" y="{y}">{escape(str(value))}</text>'

    rows = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="sans-serif" font-size="13" fill="#172839">',
            label(78, 28, title), label(365, 460, xlabel), label(78, 64, ylabel)]
    for index in range(5):
        x, y = 78 + 160 * index, 415 - 82.5 * index
        rows.extend((f'<path d="M78 {y} H718 M{x} 85 V415" stroke="#e4e9ed"/>',
                     label(x-8, 435, f'{xmin + (xmax-xmin)*index/4:.3g}'),
                     label(30, y+3, f'{ymin + (ymax-ymin)*index/4:.3g}')))
    for i, (name, values) in enumerate(series):
        color = colors[i % len(colors)]
        coords = [xy(*p) for p in values]
        if scatter:
            for x, y in coords:
                rows += [f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>',
                         label(x + 6, y - 5, name)]
        else:
            points_attr = ' '.join(f'{x:.2f},{y:.2f}' for x, y in coords)
            rows += [f'<polyline points="{points_attr}" fill="none" stroke="{color}" stroke-width="2"/>',
                     f'<circle cx="{410+i*135}" cy="59" r="4" fill="{color}"/>',
                     label(420+i*135, 63, name)]
    rows.append('</g></svg>')
    path.write_text('\n'.join(rows))


def render(directory, curves, result):
    chart(directory / 'learning_reward.svg', 'Training scalar reward by episode', 'Episode',
          'Mean scalar reward', [(name, [(r['episode'], r['mean_reward']) for r in rows])
                                 for name, rows in curves.items()])
    chart(directory / 'dqn_td_loss.svg', 'DQN training loss by episode', 'Episode',
          'Mean Huber loss', [('DQN', [(r['episode'], r['mean_td_loss'])
                                     for r in curves['DQN'] if r['mean_td_loss'] is not None])])
    for definition in ('hybrid', 'backend'):
        chart(directory / f'{definition}_tradeoff.svg', f'Watch and {definition} affective exposure',
              'Mean affective exposure', 'Mean watch ratio',
              [(name, [(r['means'][f'{definition}_affective'], r['means']['watch_ratio'])])
               for name, r in result['arms'].items()], scatter=True)

    lines = ['# Matched development evaluation', '',
             'Configuration and seeds are in `manifest.json`. Raw decisions and episodes are in '
             '`evaluation.jsonl`. Watch seconds are totals per episode, averaged across episodes.', '',
             '| Policy | Watch ratio | Watch seconds | Complete | Like | Pass | Hybrid sem / aff | Backend sem / aff | Engagement | Scalar |',
             '|---|---:|---:|---:|---:|---:|---|---|---:|---:|']
    for name, row in result['arms'].items():
        m = row['means']
        lines.append(f'| {name} | {m["watch_ratio"]:.3f} | {m["watch_seconds"]:.1f} | '
                     f'{m["completion_rate"]:.1%} | {m["like_rate"]:.1%} | {m["pass_rate"]:.1%} | '
                     f'{m["hybrid_semantic"]:.3f} / {m["hybrid_affective"]:.3f} | '
                     f'{m["backend_semantic"]:.3f} / {m["backend_affective"]:.3f} | '
                     f'{m["engagement_reward"]:.3f} | {m["scalar_reward"]:.3f} |')
    lines += ['', '| Policy | Actions | Fallback steps |', '|---|---|---:|']
    for name, row in result['arms'].items():
        actions = ', '.join(f'{key} {count}' for key, count in row['actions'].items())
        lines.append(f'| {name} | {actions} | {row["fallback_steps"]} / {row["impressions"]} |')
    lines += ['', '## Paired differences', '',
              'Average across matched seeds within each profile. Intervals are 2,000-replicate '
              'profile bootstrap intervals conditional on the selected seeds. At least eight profiles '
              'are required to display intervals. Full paired metrics are in `summary.json`.', '']
    for row in result['paired']:
        parts = []
        for name in ('watch_ratio', 'engagement_reward', 'scalar_reward', 'hybrid_semantic',
                     'hybrid_affective', 'backend_semantic', 'backend_affective'):
            stats = row['metrics'][name]
            interval = stats['ci95']
            suffix = f' [{interval[0]:+.3f}, {interval[1]:+.3f}]' if interval else ''
            parts.append(f'{name} {stats["difference"]:+.3f}{suffix}')
        lines.append(f'- {row["treatment"]} minus {row["control"]} ({row["profiles"]} profiles) — ' + ', '.join(parts))
    lines += ['', '## Training and runtime', '']
    for name, rows in curves.items():
        split = min(10, max(1, len(rows) // 2))
        first = sum(r['mean_reward'] for r in rows[:split]) / split
        last = sum(r['mean_reward'] for r in rows[-split:]) / split
        lines.append(f'- {name} ran {len(rows)} episodes. First and last {split} episode means '
                     f'were {first:.3f} and {last:.3f}.')
        if name == 'DQN':
            losses = [row['mean_td_loss'] for row in rows if row['mean_td_loss'] is not None]
            if losses:
                lines.append(f'- DQN made {sum(r["optimizer_updates"] for r in rows)} updates. '
                             f'Episode-mean Huber loss ranged from {min(losses):.4f} to {max(losses):.4f}.')
    lines += ['', 'Timings (seconds) for this invocation — ' +
              ', '.join(f'{key} {value:.1f}' for key, value in result['timing'].items()),
              f'Peak process RSS was {result["peak_rss_bytes"] / 2**20:.1f} MiB.', '',
              'Training curves mix different profiles and exploration levels. Loss and reward changes '
              'alone cannot establish convergence. Results describe synthetic feedback only.', '',
              '- [Training reward](learning_reward.svg)',
              '- [DQN TD loss](dqn_td_loss.svg)' if (directory / 'dqn_td_loss.svg').is_file() else '- No DQN loss samples.',
              '- [Hybrid exposure trade-off](hybrid_tradeoff.svg)',
              '- [Backend exposure trade-off](backend_tradeoff.svg)']
    temporary = directory / 'report.md.tmp'
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(directory / 'report.md')
