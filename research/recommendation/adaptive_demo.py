"""Lightweight paired development comparison for the Phase 3 policy baselines."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .adaptive import DiversityGreedy, RuleAdaptive
from .catalogue import load_local_database
from .evaluate import outcome_metrics, rollout
from .exposure import ExposureConfig
from .factorial import arm_factory, configuration, plan
from .four_pools import FourPoolRetriever, POOL_ORDER
from .observable_state import ObservableSession
from .policy import FixedPool
from .reward import selected_costs

EXPOSURES = {'hybrid': ExposureConfig('normalized', 10, .2, .5), 'backend': ExposureConfig()}
DEVELOPMENT_PROFILES = (100000, 100001, 100002)
PENALTIES = (.05, .2, .4)


def reference_and_adaptive(reference):
    return {
        **reference,
        'RuleAdaptive': RuleAdaptive(),
        **{f'SemanticGreedy/{weight:g}': DiversityGreedy(weight) for weight in PENALTIES},
        **{f'CombinedGreedy/{weight:g}': DiversityGreedy(weight, weight) for weight in PENALTIES},
    }


def episode(catalogue, retriever, policy, seeds, config, exposure_name, write, *, reward_config=None):
    secondary = 'hybrid' if exposure_name == 'backend' else 'backend'
    history = ObservableSession(catalogue, exposure_config=EXPOSURES[secondary])
    actions, fallbacks, reasons = Counter(), Counter(), Counter()
    exposure_totals = {name: np.zeros(2) for name in EXPOSURES}
    fallback_steps = 0

    def log(state, decision, feedback, weight, observation, reward=None):
        nonlocal fallback_steps
        primary_costs = selected_costs(state, decision.video_id)
        secondary_costs = history.snapshot((decision.video_id,)).candidates[0]
        costs = {}
        for name, row in ((exposure_name, primary_costs), (secondary, secondary_costs)):
            costs[name] = {'semantic': row.semantic_saturation, 'affective': row.affective_saturation}
            exposure_totals[name] += (row.semantic_saturation, row.affective_saturation)

        action = 'Union' if decision.action is None else POOL_ORDER[decision.action]
        actions[action] += 1
        reason, preferred = None, ()
        if isinstance(policy, RuleAdaptive):
            choice = policy.explain(state)
            reason, preferred = choice.reason, choice.fallback_from
        elif isinstance(policy, FixedPool) and decision.action != policy.action:
            preferred = (policy.action,)
        if reason is not None:
            reasons[reason] += 1
        if preferred:
            fallback_steps += 1
            fallbacks.update(POOL_ORDER[i] for i in preferred)
        write({'type': 'decision', 'step': state.step, 'decision': asdict(decision),
               'availability': state.availability, 'exposure': costs, 'feedback': asdict(feedback),
               **({'reward': asdict(reward)} if reward is not None else {}),
               'reason': reason, 'fallback_from': [POOL_ORDER[i] for i in preferred],
               'memberships': [POOL_ORDER[i] for i, _ in state.candidate_union[decision.video_id]]})
        history.record(feedback)

    outcomes = rollout(catalogue, retriever, policy, seeds, config=config, log=log,
                       exposure_config=EXPOSURES[exposure_name], reward_config=reward_config)
    count = outcomes['impressions']
    return {'outcomes': outcomes, 'measured_exposure': {
                key: (total / count).tolist() for key, total in exposure_totals.items()},
            'action_counts': dict(actions), 'fallback_steps': fallback_steps,
            'fallback_from_counts': dict(fallbacks), 'rule_reasons': dict(reasons)}


def compare(catalogue, write):
    design = plan('development')
    retriever = FourPoolRetriever(catalogue)
    environment, quality = design['environment'][0], design['quality'][0]
    factory = arm_factory(design)
    examples = reference_and_adaptive(factory(DEVELOPMENT_PROFILES[0], environment))
    write({'type': 'manifest', 'profiles': DEVELOPMENT_PROFILES, 'environment': environment,
           'quality': quality, 'catalogue_size': len(catalogue.records),
           'exposures': {name: asdict(config) for name, config in EXPOSURES.items()},
           'policies': {name: asdict(policy) for name, policy in examples.items()
                        if hasattr(policy, '__dataclass_fields__')}})
    collected = defaultdict(list)
    for formulation in EXPOSURES:
        for profile in DEVELOPMENT_PROFILES:
            seeds = profile, environment, quality
            config = configuration(design['assignments'][str(profile)])
            for name, policy in reference_and_adaptive(factory(profile, environment)).items():
                key = {'formulation': formulation, 'policy': name, 'seeds': seeds}
                result = episode(catalogue, retriever, policy, seeds, config, formulation,
                                 lambda row: write({**key, **row}))
                collected[formulation, name].append(result)
                write({'type': 'episode', **key, 'config': asdict(config), **result})
    for (formulation, name), rows in collected.items():
        metrics = [outcome_metrics(row['outcomes']) for row in rows]
        actions, fallback_from, reasons = Counter(), Counter(), Counter()
        for row in rows:
            actions.update(row['action_counts'])
            fallback_from.update(row['fallback_from_counts'])
            reasons.update(row['rule_reasons'])
        write({'type': 'summary', 'formulation': formulation, 'policy': name,
               'outcomes': {key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]},
               'exposure': {key: np.mean([row['measured_exposure'][key] for row in rows], axis=0).tolist()
                            for key in EXPOSURES},
               'action_counts': dict(actions), 'fallback_steps': sum(row['fallback_steps'] for row in rows),
               'fallback_from_counts': dict(fallback_from), 'rule_reasons': dict(reasons)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    catalogue = load_local_database()
    with args.output.open('x') as output:
        compare(catalogue, lambda row: output.write(json.dumps(row, allow_nan=False) + '\n'))
    print(f'Wrote development-only comparison to {args.output}')


if __name__ == '__main__':
    main()
