"""Compare exposure costs on frozen development candidates without serving any items."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from backend.user_state import affective_saturation as affective
from backend.user_state import topic_saturation as topic

from .catalogue import load_local_database
from .exposure import ExposureConfig, annotation, js_distance, normalized_exposure
from .factorial import encoded
from .observable_state import ObservableSession, affect_profile
from .policy import Feedback, PolicyState


def bridge(catalogue, ids, session):
    """Hold similarities fixed while changing the history and temporal weights."""
    exposure = session.user_state()['watch_exposures']
    by_id = {row['video_id']: row for row in exposure}
    recent = session.feedback[-10:][::-1]
    old_ids = [row['video_id'] for row in exposure]
    new_ids = [row.video_id for row in recent]
    windows = {
        'normalized_backend_weights': old_ids,
        'normalized_recent_watched': [video_id for video_id in new_ids if video_id in by_id],
        'normalized_served_clock': new_ids,
        'normalized_served_tv': new_ids,
        'normalized_served_js_matched': new_ids,
    }
    output = {name: [] for name in windows}
    clock_weights = [.5 ** ((session.now - at).total_seconds()
                           / (60 * topic.RECENCY_HALF_LIFE_MINUTES))
                     for at in reversed(completion_times(session)[-10:])]
    step_weights = np.exp(-.2 * np.arange(len(new_ids)))

    def weighted(values, weights):
        return float(np.average(values, weights=weights)) if len(weights) else 0.

    def record(video_id):
        return catalogue.records[catalogue.id_to_row[video_id]]

    for candidate_id in ids:
        candidate = record(candidate_id)
        ce, _ = annotation(candidate)
        base = affective._validate_affect_profile(affect_profile(candidate), 'Candidate')
        vector = catalogue.embeddings[catalogue.id_to_row[candidate_id]].astype(float)
        similarities = {}
        for video_id in set(old_ids + new_ids):
            item = record(video_id)
            pe, _ = annotation(item)
            past = affective._validate_affect_profile(affect_profile(item), 'Exposure')
            other = catalogue.embeddings[catalogue.id_to_row[video_id]].astype(float)
            cosine = float(np.clip((vector @ other) / (np.linalg.norm(vector) * np.linalg.norm(other)), 0, 1))
            tv = affective._calculate_affect_similarity(base, past)
            # Swap only the emotion term. Keep backend VA similarity and weights.
            emotion_tv = np.abs(ce - pe).sum() / 2
            js = tv + affective.EMOTION_WEIGHT * (emotion_tv - float(js_distance(ce, pe)))
            similarities[video_id] = cosine, tv, js
        for name, history in windows.items():
            if name in ('normalized_backend_weights', 'normalized_recent_watched'):
                sw = [min(1, by_id[v]['watch_duration_ms'] / topic.EXPOSURE_MAX_WATCH_MS)
                      * .5 ** (by_id[v]['age_minutes'] / topic.RECENCY_HALF_LIFE_MINUTES) for v in history]
                aw = [min(1, by_id[v]['watch_duration_ms'] / affective.EXPOSURE_MAX_WATCH_MS)
                      * .5 ** (by_id[v]['age_minutes'] / affective.RECENCY_HALF_LIFE_MINUTES) for v in history]
            elif name == 'normalized_served_clock':
                sw = aw = clock_weights
            else:
                sw = aw = step_weights
            affect_index = 2 if name == 'normalized_served_js_matched' else 1
            output[name].append((weighted([similarities[v][0] for v in history], sw),
                                 weighted([similarities[v][affect_index] for v in history], aw)))
    return output


def completion_times(session):
    # Same Phase 1 timestamps, including passes that have only a skip marker.
    return list(dict.fromkeys(event['occurred_at'] for event in session.events))


def distributions(states, baseline):
    def stats(values):
        values = np.asarray(values)
        return {'mean': float(values.mean()), 'quantiles_05_50_95': np.quantile(values, [.05, .5, .95]).tolist(),
                'above_90': float((values > .90).mean()), 'above_95': float((values > .95).mean())}

    stacked = np.concatenate(states)
    correlation = float(np.corrcoef(stacked.T)[0, 1]) if np.all(np.ptp(stacked, axis=0) > 0) else None
    output = {'semantic_affective_pearson': correlation}
    for col, name in enumerate(('semantic', 'affective')):
        differences, comparable, baseline_pairs, tie_changes = 0, 0, 0, 0
        lowest_changed = []
        for values, old in zip(states, baseline, strict=True):
            i, j = np.triu_indices(len(values), 1)
            left = np.sign(np.round(values[i, col] - values[j, col], 6))
            right = np.sign(np.round(old[i, col] - old[j, col], 6))
            non_ties = (left != 0) & (right != 0)
            comparable += int(non_ties.sum())
            baseline_pairs += len(left)
            differences += int((left * right < 0).sum())
            tie_changes += int(((left == 0) != (right == 0)).sum())
            if np.ptp(old[:, col]) > 0 and np.ptp(values[:, col]) > 0:
                lowest_changed.append(np.argmin(values[:, col]) != np.argmin(old[:, col]))
        output[name] = {
            **stats(stacked[:, col]),
            'mean_within_state_range': float(np.mean([np.ptp(v[:, col]) for v in states])),
            'mean_within_state_variance': float(np.mean([np.var(v[:, col]) for v in states])),
            'discordance_non_tied_pairs': differences / comparable if comparable else None,
            'tie_change_fraction': tie_changes / baseline_pairs if baseline_pairs else None,
            'lowest_cost_candidate_changed': float(np.mean(lowest_changed)) if lowest_changed else None,
            'by_step': {str(step): stats(np.concatenate([v[:, col] for v in states[step - 1::30]]))
                        for step in range(1, 31)},
        }
    return output


def run_diagnostic(root, catalogue):
    digest = sha256(catalogue.embeddings.tobytes())
    for record in catalogue.records:
        digest.update(encoded(asdict(record)).encode())
    captured = defaultdict(list)
    for condition in ('heterogeneous', 'homogeneous'):
        for batch in (32, 60):
            with (root / 'development' / condition / f'batch-{batch:03}.jsonl').open() as stream:
                header = json.loads(next(stream))
                if header['split'] != 'development' or header['catalogue_sha256'] != digest.hexdigest():
                    raise ValueError('Development snapshot catalogue mismatch')
                session = ObservableSession(catalogue)
                steps = 0
                for line in stream:
                    row = json.loads(line)
                    if (row['type'] != 'decision' or row['policy'] != 'Current'
                            or row['seeds'][1] != 110000):
                        continue
                    state = PolicyState.from_dict(row['state'])
                    assert state.served_ids == tuple(item.video_id for item in session.feedback)
                    assert state.step == steps + 1
                    ids = tuple(state.candidate_union)
                    base = list(session.backend_exposure(ids, session.user_state()['watch_exposures']))
                    captured['backend'].append(np.asarray(base))
                    for name, values in bridge(catalogue, ids, session).items():
                        captured[name].append(np.asarray(values))
                    for k, gamma, alpha in product((5, 10, 20), (.1, .2, .4), (0, .5, 1)):
                        config = ExposureConfig('normalized', k, gamma, alpha)
                        values = normalized_exposure(catalogue, ids, state.served_ids, config)
                        captured[f'normalized_k{k}_g{gamma}_a{alpha}'].append(np.asarray(list(values)))
                    session.record(Feedback(**row['outcome']))
                    steps += 1
                assert steps == 30
    return {'states': len(captured['backend']), 'candidate_rows': sum(map(len, captured['backend'])),
            'sampling': {'conditions': ['heterogeneous', 'homogeneous'], 'batches': [32, 60],
                         'policy': 'Current', 'environment_seed': 110000},
            'js_vs_matched_tv': distributions(captured['normalized_served_js_matched'],
                                             captured['normalized_served_tv'])['affective'],
            'variants': {name: distributions(values, captured['backend'])
                         for name, values in captured.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run_diagnostic(args.root, load_local_database())
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
