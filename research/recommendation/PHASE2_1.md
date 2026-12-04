# Phase 2.1 · Exposure formulation comparison

The backend exposure calculation remains the default. Use
`ExposureConfig('normalized', k=10, gamma=0.2, alpha=1)` with
`InteractionRunner` or pass `--exposure normalized --exposure-k 10
--exposure-gamma 0.2 --exposure-alpha 1` to `evaluate`. No policy score,
retrieval rule, memory update, reward equation, or simulator response changed.

The normalized variant averages clipped-positive cosine over the most recent
K served impressions. The newest impression has weight one. The affective
variant averages one minus the alpha-weighted combination of square-root
base-2 Jensen–Shannon divergence and normalized Euclidean valence/arousal
distance. Alpha 0 is VA-only, 0.5 is hybrid, and 1 is emotion-only. Served
exposures include immediate passes. They describe what was offered, whereas
the backend scores describe watched exposure.

Empty history yields zero. Invalid or missing historical affect annotations
are excluded from the affect denominator, preserving other impressions' ages
and semantic contributions. If none remain, affective cost is zero. Invalid
candidate affect fails explicitly. The retained catalogue already validates
affect annotations. The production backend equations were left intact.

## Matched comparison

The diagnostic reuses pre-decision candidate unions and reconstructs history
from preceding public outcomes in Current-policy snapshots. It checks the
catalogue fingerprint. It uses both development conditions, batch 032 and
batch 060, environment seed 110000. Several formerly verified archive batches
are absent from the current working directory. The comparison uses the two
retained detailed batches available in both conditions. No missing episodes
were regenerated.

The bridge keeps the existing TV/VA similarity while replacing accumulation
with a weighted mean using the same watch strengths and clock decay. It then
restricts to watches in the last ten offers, includes all ten offers with
clock-only weights, and changes to step weights. At fixed served history and
step weights it replaces only TV with Jensen–Shannon, holding the original
VA terms and their weights fixed. The proposed VA/JSD mixture is tested
separately. The sensitivity grid is all 27 combinations of K, gamma and alpha.

```sh
.venv/bin/python -B -m unittest discover -s research/recommendation/tests
.venv/bin/python -B -m unittest discover -s backend/tests/user_state
.venv/bin/python -B -m research.recommendation.exposure_diagnostic \
  --root research/recommendation/local/stage5b_factorial \
  --output research/recommendation/local/phase21_exposure.json
```

The JSON report contains means and 5th, 50th and 95th percentiles per step,
high-cost frequencies, mean within-state ranges and variances, pooled
semantic–affective Pearson correlations, pairwise ordering discordance and
tie changes, and the fraction of states where the lowest-cost candidate
changes. These are descriptive comparisons on fixed candidate sets. They
do not estimate policy outcomes or empirical wellbeing.

## Controlled histories

For a candidate matching A and an alternative B with orthogonal semantic
embedding, disjoint emotions and opposite VA endpoints, the semantic and
affective costs coincide in this synthetic control. Watched offers last ten
seconds each.

| History | Backend costs | Normalized costs |
|---|---:|---:|
| Five watched A impressions | .5623 | 1.0000 |
| Alternating watched B/A/B/A/B | .2815 | .3922 |
| Five immediate passes on A | .0000 | 1.0000 |
| Watched A, then passed B | .1535 | .4502 |

The normalized cost reaches one after even a single identical offer. It
measures the weighted proportion of recent similarity and does not accumulate
with viewing dose. A passed item can raise or lower cost depending on what it
resembles and how it displaces earlier offers. This difference is intentional.

## Development results

The matched sample contains 120 decision states and 4,166 candidate rows.
All variants saw identical candidates and public history at each step. Counts
and fractions here are descriptive. Candidates and adjacent steps are dependent.

| Formulation | Mean semantic / affective | >.90 semantic / affective | >.95 semantic / affective | Mean within-state variance semantic / affective | Correlation |
|---|---|---|---|---|---:|
| Backend accumulated TV/VA | .7200 / .7641 | 30.39% / 43.73% | 13.13% / 26.33% | .0003 / .0021 | .9825 |
| Mean with original watch weights and original similarity | .6040 / .7381 | 0% / 13.06% | 0% / 3.48% | .0015 / .0126 | .7527 |
| Served, step-weighted, matched TV/VA | .5968 / .7469 | 0% / 10.11% | 0% / 1.70% | .0022 / .0108 | .7592 |
| Served, step-weighted, JS swap only | .5968 / .7381 | 0% / 6.02% | 0% / .34% | .0022 / .0092 | .7773 |
| Normalized VA-only | .5968 / .8375 | 0% / 28.64% | 0% / 6.17% | .0022 / .0044 | .8304 |
| Normalized hybrid | .5968 / .7297 | 0% / 5.69% | 0% / .34% | .0022 / .0100 | .7641 |
| Normalized emotion-only | .5968 / .6218 | 0% / 1.51% | 0% / .19% | .0022 / .0197 | .6465 |

The mean backend semantic/affective costs rose from .435/.489 at step 5
to .957/.978 at step 30. The normalized hybrid was .647/.786 and .588/.712
at those steps. Mean within-state ranges were .054/.146 for backend and
.159/.350 for the hybrid. The complete per-step distributions are in the JSON.

Changing only the aggregation with the original weights reversed zero
non-tied candidate pairs, consistent with the backend's monotone transform.
Replacing only the TV emotion term with JS under the same served window and
step weights reversed 4.72% of non-tied affective pairs, even though its
within-state variance fell. The proposed hybrid reversed 16.54% of semantic
and 22.41% of affective non-tied pairs relative to backend. The respective
lowest-cost candidate changed in 72.41% and 30.17% of states where both
formulations had nonconstant costs.

Across K and gamma, normalized semantic means ranged from .5962 to .5972,
with mean within-state range .1441–.1786. At alpha=1 the affective mean ranged
from .6195 to .6225. Changing alpha at K=10 and gamma=.2 moved the affective
mean from .8375 (VA-only) to .7297 (hybrid) to .6218 (emotion-only).
Similarity definition mattered more for the mean in this sample than the
tested recency settings. That does not imply the same ranking or policy
sensitivity on other histories.

### Phase 3 recommendation

Use the normalized served-impression hybrid (K=10, gamma=.2, alpha=.5) as the
primary experimental alternative when the target is repetition in the *offered
feed*. Retain backend watched accumulation as the reference and run the
emotion-only variant as an ablation. The hybrid explicitly retains both
emotion-distribution and VA signals. Normalization keeps its scale tied to
recent composition over the session. It treats passes as offers and cannot
measure consumed dose, so retain watched accumulation if consumed exposure
is the target. Keep the implementation default on backend until this choice
is approved. These diagnostics provide no basis for tuning reward coefficients
or claiming better recommendations or wellbeing.

All 104 research and 102 backend user-state tests passed. A matched unit
regression confirmed that replacing exposure costs alone left fixed reference
choices and public outcomes unchanged.
