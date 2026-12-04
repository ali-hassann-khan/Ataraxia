# Phase 3 · Adaptive non-RL baselines

`DiversityGreedy(lambda_sem, lambda_aff)` selects the available pool head that
maximizes STM cosine minus the weighted semantic and affective exposure costs.
Semantic greedy sets lambda_aff to zero. Combined greedy uses both. These
coefficients belong to the decision score and do not change Phase 2 reward.
All candidate comparisons use the common STM cosine in `union_stm_scores`,
including Stable candidates. Ties resolve by canonical video ID then fixed
action order. Empty pools are masked. Overlapping heads remain distinct actions.

All new selectors use the existing four pool heads. This keeps their selectable
items identical to the four-action fixed and uniform references. The original
relevance-only reference still sees the full union. It serves the global STM
cosine maximum, which is already the Current head, and is reported separately
in the logs. Selection below a pool head is outside this experiment.

## RuleAdaptive

Rules are evaluated in order. First try Recovery if behaviour is strained,
fatigue and recovery need meet their gates, and the Recovery head passes the
suitability and common relevance checks. Next try Diverse if either Current
exposure cost meets its gate and Diverse strictly reduces the sum of both costs
while passing the relevance check. Otherwise use the combined greedy score on
Current and eligible Stable. If Current is unavailable, use the combined score
over available heads. The latter path is defensive because a nonempty Stage 4C
bundle normally has a Current head. Log each triggered preference that is
unavailable or fails a gate. One step can have multiple rejected preferences.

| Configurable threshold | Initial value | Rationale |
|---|---:|---|
| Consecutive passes | 2 | Require a repeated signal before a pass streak can trigger the Recovery check. |
| Recent pass fraction and minimum sample | .50 over at least 5 impressions | Require a substantial pass share and avoid using one or two impressions as rate evidence. The rate window is up to ten. |
| Watch-ratio drop | .15 | A 15-point drop across the existing five-versus-five windows is a material change at the scale of this synthetic measure. Missing trend values do not trigger the rule. |
| Fatigue risk and recovery need | .20 each | A .20 risk corresponds to the contribution of the backend's maximal early-departure term alone after its .8 current-fatigue weight. Requiring strained behaviour as well guards against reacting to accumulated watch time alone. Recovery need currently mirrors fatigue risk, so these gates are redundant under today's estimator. |
| Minimum recovery suitability | .60 | Reuses Stage 2's existing absolute annotation floor. |
| Maximum STM cosine drop from Current | .15 | Reuses Stage 2's default relevance-drop scale as a common guard for recovery, diversity, and stable-interest alternatives. |
| Current semantic or affective cost | .75 | Provisional high-similarity trigger on the unit scale, evaluated with strict cost improvement. Backend accumulated and hybrid costs can cross it at very different rates. |
| Combined score weights in the default rule | .20 each | A full unit of exposure would trade against .20 cosine units. This is an interpretable starting scale and was not fitted. |

The behavioural thresholds are decision heuristics, with no clinical
interpretation or empirical calibration. None were tuned on the smoke.

## Matched development comparison

```sh
.venv/bin/python -B -m unittest discover -s research/recommendation/tests
.venv/bin/python -B -m unittest discover -s backend/tests/user_state
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -m research.recommendation.adaptive_demo \
  --output research/recommendation/local/phase3_development.jsonl
```

Three frozen heterogeneous development profiles (100000–100002) ran for 30
steps each per arm, with environment seed 110000 and quality seed 120000.
Primary decisions use normalized Jensen–Shannon/Euclidean hybrid exposure
(K=10, gamma=.2, alpha=.5). A separate run uses backend accumulated exposure.
Both metric definitions are measured on every selected item from its own
pre-decision history in both runs. Compare exposure outcomes under the same
definition across arms. All greedy sensitivity arms use .05, .20, or .40
for the semantic weight and, where enabled, the same affective weight.
The JSONL includes per-step observations, both cost pairs, action masks, pool
memberships and choices, rule reasons and fallback records, per-episode outcomes,
and aggregate summaries. Pairing matches response draws at corresponding steps.
Different policy actions can change subsequent states and responses.

## Results

The run covered all 2,317 catalogue items through retrieval, 78 episodes and
2,340 interactions. Each arm/formulation cell contains 90 interactions. All
six reference trajectories, public feedback, and dual exposure measurements
matched across the two formulations. Relevance and Current also served the
same videos. Watch seconds below are mean total seconds per 30-step episode.
Exposure pairs list semantic then affective averages for the served items.

| Decision exposure | Policy | Watch ratio | Watch seconds | Completion / Like / pass | Measured hybrid | Measured backend |
|---|---|---:|---:|---|---|---|
| Both | Relevance / Current | .424 | 447.5 | 27.8% / 3.3% / 37.8% | .688 / .774 | .732 / .763 |
| Both | Stable | .497 | 481.1 | 33.3% / 3.3% / 30.0% | .628 / .733 | .716 / .752 |
| Both | Recovery | .501 | 520.1 | 32.2% / 3.3% / 28.9% | .608 / .853 | .676 / .756 |
| Both | Diverse | .491 | 676.6 | 28.9% / 2.2% / 32.2% | .440 / .661 | .700 / .783 |
| Both | Uniform | .532 | 655.1 | 34.4% / 3.3% / 27.8% | .570 / .645 | .746 / .771 |
| Hybrid | Semantic greedy .20 | .424 | 447.5 | 27.8% / 3.3% / 37.8% | .688 / .774 | .732 / .763 |
| Hybrid | Combined greedy .20 | .435 | 459.9 | 27.8% / 3.3% / 36.7% | .670 / .752 | .715 / .744 |
| Hybrid | Rule adaptive | .484 | 612.2 | 33.3% / 3.3% / 34.4% | .571 / .679 | .716 / .745 |
| Backend | Both greedies .20 | .424 | 447.5 | 27.8% / 3.3% / 37.8% | .688 / .774 | .732 / .763 |
| Backend | Rule adaptive | .488 | 597.0 | 28.9% / 3.3% / 31.1% | .562 / .690 | .719 / .762 |

| Policy / decision exposure | Current | Stable | Recovery | Diverse | Fallback steps |
|---|---:|---:|---:|---:|---:|
| Current / both | 90 | 0 | 0 | 0 | 0 |
| Stable / both | 0 | 90 | 0 | 0 | 0 |
| Recovery / both | 15 | 0 | 75 | 0 | 15 |
| Diverse / both | 2 | 0 | 0 | 88 | 2 |
| Uniform / both | 19 | 26 | 24 | 21 | 0 |
| Rule / hybrid | 36 | 0 | 33 | 21 | 5 |
| Rule / backend | 27 | 0 | 26 | 37 | 7 |
| Combined greedy .20 / hybrid | 88 | 0 | 2 | 0 | 0 |
| Combined greedy .40 / hybrid | 75 | 4 | 7 | 4 | 0 |
| Semantic greedy .40 / hybrid | 89 | 1 | 0 | 0 | 0 |

Relevance emits a union decision and matches Current's selections. Both
backend greedies matched Current at all tested weights. Both hybrid greedies
matched Current at .05. Hybrid Semantic greedy at .40 changed one decision
with no mean watch-ratio change at three decimal places. Hybrid Combined
greedy moved from .424 to .435 to .471 watch ratio across the .05, .20 and
.40 weights, and hybrid affective cost moved from .774 to .752 to .645.
These results reflect complete trajectories and are not fixed-history causal
effects. No weight was selected from the sweep.

Diverse illustrates why both exposure definitions matter. It reduced hybrid
affective exposure versus Current (.661 versus .774) while increasing backend
affective exposure (.783 versus .763). Uniform had the largest mean watch
ratio in this small run. Neither that ordering nor the observed greedy changes
are suitable for declaring a winner based on three profiles and one seed.
Recovery suitability is an item annotation. The rule's use of fatigue and
recovery estimates does not validate their relationship to actual wellbeing.

All 109 research tests and 102 backend user-state tests passed. Phase 2.1's
saved-snapshot diagnostic reproduced byte-for-byte before its separate commit.
The Phase 3 code is ready for contextual-bandit interface work. Keep the
same action masks and reference arms, preserve dual exposure measurement,
and use a larger development sample before selecting thresholds or weights.
