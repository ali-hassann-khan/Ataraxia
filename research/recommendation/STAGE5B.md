# Stage 5B · Shared policy evaluation

`policy.py` defines immutable pre-decision state and interfaces for pool
selectors and candidate-union rerankers. State contains the public feedback
window (last ten interactions), served IDs, both memory vectors, onboarding
categories, public category and affect exposure, and ranked candidates with
features and per-pool scores. A missing Like is represented as null. State
contains no simulator object, latent preference, synthetic quality, or random
draws. `PolicyState.from_dict` restores a saved JSON snapshot.

Action indices are 0 Current, 1 Stable, 2 Recovery, and 3 Diverse. The resolver
uses each available pool's first candidate and preserves Stage 2 rank and
canonical-ID ties. Overlapping actions remain separately available. The union
deduplicates by video ID while retaining pool memberships. Invalid decisions
raise an error. No policy is called when the catalogue is exhausted.

`InteractionRunner` applies public feedback once, updates both memories, and
refreshes Stage 4C pools with the same served history. A pass still excludes its
video. The simulator owns the response and end conditions. The playground uses
the same runner for manual submissions and simulator steps. In Simulator mode
select an automatic policy and press **Step policy**. The last decision shows
the action or union choice, served video, and availability. Manual candidate
selection remains available, and browser session resets still preserve LTM.

## Comparison protocols

- **Same history** uses the pre-decision snapshots from the fixed Current
  trajectories. Every policy sees identical inputs. The CLI records all
  choices and counts agreement with the served ID. It attaches outcomes only
  to the served item.
- **Paired rollouts** initialize a fresh simulator and fresh memories per arm.
  They match profile, environment, and explicit catalogue-quality seeds using
  Stage 3C conventions and enable Stage 4A.1 Likes. Uniform uses a separate
  seed domain and a step-keyed draw. The two seed splits have disjoint profile,
  environment, and quality seeds. Only development was run.
- **Selector-controlled comparison** covers fixed Current, Stable, Recovery,
  Diverse and uniform-available. A fixed arm falls back to the first available
  action in the fixed order. Uniform draws across available actions, so a video
  at several pool heads can receive more probability than other videos.
- **End-to-end comparison** includes the union relevance reranker. It compares
  one STM cosine across all union IDs, using cached Stage 2 relevance for
  Current/Recovery/Diverse and the same exact cosine for Stable-only IDs. On
  this provider, Current already contains the global STM argmax. Accordingly,
  the relevance arm is a useful equivalence check and gives no additional
  treatment contrast against Current.

The JSONL manifest fingerprints the ordered catalogue features and embeddings
and the research Python sources, and records the Git base, Python and NumPy
versions, configs, seed plan and policy definitions. Records keyed by seed
triple, policy and step include the exact public snapshot, action and served
ID, public outcome and next observation. Episode summaries carry watch metrics,
completion/pass/Like counts and denominators, category counts and repeats,
exposure summaries, and mean served Gemini recovery annotation. Availability,
fallbacks and duplicate heads are retrieval or decision diagnostics. No metric
claims psychological harm or recovery, and the study uses synthetic responses.

```sh
.venv/bin/python -B -m unittest discover -s research/recommendation/tests
.venv/bin/python -B -m research.recommendation.evaluate \
  --split development --output research/recommendation/local/stage5b_development_validated.jsonl
.venv/bin/python -m streamlit run research/recommendation/playground/app.py \
  --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Use a new output filename to rerun the evaluation.

## Development results

The local 2,317-video catalogue was evaluated on 8 profiles crossed with 3
environment and quality seed pairs. Each arm had 24 episodes of 30 interactions
(720 impressions). The same-history analysis used the 720 Current snapshots.

| Policy | Mean watch ratio | Paired delta vs Current | Completions / passes / Likes | Fallbacks | Same-history agreement |
|---|---:|---:|---:|---:|---:|
| Relevance union | .4367 | .0000 | 237 / 296 / 39 | 0 | 720 / 720 |
| Current | .4367 | .0000 | 237 / 296 / 39 | 0 | 720 / 720 |
| Stable | .4665 | +.0298 | 256 / 279 / 39 | 0 | 75 / 720 |
| Recovery | .4474 | +.0107 | 245 / 292 / 34 | 106 | 3 / 720 |
| Diverse | .4194 | −.0173 | 228 / 318 / 29 | 34 | 3 / 720 |
| Uniform | .4537 | +.0169 | 248 / 289 / 35 | 0 | 187 / 720 |

These small development summaries do not establish a policy winner.
Their paired watch-ratio deltas vary by profile, and the Recovery and Diverse
arms used Current fallback on some steps. Union relevance and Current selected
the same items in this run. It remains useful to compare later adaptive
policies that can actually choose different items under the shared interface.
Full snapshots are intentionally verbose and stored in the ignored local
research directory.

All 83 research tests passed, including the previous 77. Streamlit's test
harness exercised manual submission, automatic simulator stepping, manual
candidate stepping in simulator mode, rerun deduplication, LTM retention and
user reset.

Two complete development runs produced byte-identical decision, episode and
summary records. Saved choice replay also matched all 720 same-history
snapshots, and all 4,320 served decisions respected session exclusions.

## Expanded evaluation plan

The table above is the earlier 8-profile pilot. The expanded benchmark has
been prepared for local execution. The seed namespaces are disjoint across splits.

| Split | Profile IDs | Environment seeds | Quality seeds | Episodes per arm |
|---|---|---|---|---:|
| Development | 1000–1063 | 901–903 | 1901–1903 | 192 |
| Final | 2000–2127 | 1101–1106 | 2101–2106 | 768 |

Pair environment and quality seeds by position. All six arms use the same
profile and seed triples within a split. Use development for iteration and
freeze configurations before final evaluation.

The initialization-only audit used Stage 3C's existing profile generator.
Onboarding samples two distinct categories uniformly from the 18 eligible
categories. The public vector equally weights their normalized centroids.
Private initial preference uses a symmetric Dirichlet(1,1) mixture and
Gaussian directional noise of 0.10 / sqrt(1024) per coordinate before normalization.
No balancing, profile screening, or assignment to behavioural archetypes was applied.

| Split | Categories covered | Distinct pairs | Profiles per category | Initial latent/onboarding cosine min / median / max |
|---|---:|---:|---:|---:|
| Development | 18 / 18 | 53 | 2–12 | .9571 / .9906 / .9949 |
| Final | 18 / 18 | 89 | 11–20 | .9508 / .9884 / .9950 |

All profiles use the same behavioural parameters. Engagement uses intercept
2.0, distance weight 2.0, repetition weight 1.0 and lapse 0. Watch continuation
uses intercept 0, utility weight 1.0, item-quality mixture weight 0.25 and
20 progress units. Synthetic qualities are uniform on [-1,1] and shared by
arms with the same quality seed. Repetition and affect exposure retention are
both 0.8. Engagement enables preference drift with rate 0.02 and transition
noise 0.005 / sqrt(1024) per coordinate. Likes retain intercept −4, affinity
and watch slopes 1, and propensity scale 0. All episodes have a maximum of
30 interactions. Profile variation here comes from interests and seeded
responses. There are no low/high repetition or engagement cohorts.

Schema 2 logs each profile's paired difference versus Current for each metric.
It averages matched seed differences within profile, then reports equal-profile
means and percentile 95% intervals from 2,000 profile bootstrap replicates
(seed 5106). These intervals condition on the selected environment/quality
seed sets. Undefined rates stay null and matched pair counts are reported.
Independent metrics include watch ratio and seconds, completion, pass and
Like rates, category coverage and adjacent repetition, and mean per-item
recovery annotation. Fallback frequencies use impressions as denominator.
Episode records retain counts and exposure summaries.

Budget roughly 15 minutes and 3 GB for development, and about one hour and
12 GB for final. These are extrapolations from the earlier 4,320-decision
local pilot, not measurements of the expanded runs.

```sh
.venv/bin/python -B -m research.recommendation.evaluate --split development --profiles-only
.venv/bin/python -B -m research.recommendation.evaluate --split final --profiles-only
.venv/bin/python -B -m research.recommendation.evaluate --split development --output research/recommendation/local/stage5b_dev64.jsonl
.venv/bin/python -B -m research.recommendation.evaluate --split final --output research/recommendation/local/stage5b_final128.jsonl
```

## Full-factorial evaluation

This design supersedes the 64/128-profile proposal for the next benchmark.
Use the `factorial` entry point. The older evaluator CLI remains available
for reproducing earlier designs.

| Axis | Four levels |
|---|---|
| Engagement intercept | 1.5, 1.75, 2.25, 2.5 |
| Engagement distance coefficient | 1.5, 1.75, 2.25, 2.5 |
| Repetition weight | 0, 0.25, 1, 2 |
| Drift (interest rate, transition noise) | (0, 0), (.01, .0025), (.02, .005), (.03, .0075) |
| Like intercept | −4.75, −4.25, −3.75, −3.25 |
| Watch intercept | −0.5, −0.25, 0.25, 0.5 |

Repetition levels and the stationary/default drift anchors come from Stage 3C.
The other levels are synthetic perturbations, as are the half and 1.5× drift
settings. The homogeneous reference uses the original Stage 5B config. Profile
and response equations, Like noise scale, item quality, and policy decision
rules remain as before.

| Split | Profiles | Environment | Quality | Policy namespace |
|---|---|---|---|---|
| Development | 100000–104095 | 110000–110002 | 120000–120002 | 130000 |
| Final | 200000–204095 | 210000–210005 | 220000–220005 | 230000 |

Each split permutes the complete Cartesian product independently with
`SeedSequence([5107, split_index])` using canonical axis order. Each combination
occurs once per split. Environment and quality keys pair by position. The
uniform policy uses a lossless integer encoding of its namespace, profile and
environment, then its existing step-keyed draw. Initial interests are independently
seeded across splits. Within a profile, both conditions and all arms share the
initial interest and matched response draws. The coefficient assignment lives
only in the evaluator and frozen design, outside the public policy snapshot.

Both assignments were frozen in `local/stage5b_factorial/design.json` before any
factorial outcomes were generated. Final run and summary access require
`--confirm-final`. Use development outcomes exclusively for tuning and freeze
policy code and settings before invoking final. The initialization-only
development audit covered all 18 categories and all 153 distinct category pairs.
Category counts ranged from 410 to 492. Initial latent/onboarding cosine had
minimum 0.9375, median 0.9869 and maximum 0.9954.

### Logging, resumption, and cost

The runner keeps complete episode metrics for all profiles and seed pairs,
and counts same-history decisions even when their snapshots are omitted.
It logs replayable decision snapshots for 32 fixed profiles per split
(every 128th profile ID). The summary computes the same per-profile paired
differences and clustered intervals as above. Each condition has 128 independent
32-profile batches. Batches are written to temporary files and atomically
published on completion. A retry skips completed batches with matching
metadata. An interrupted batch restarts from its first profile. The summary
requires all expected episode keys and compatible metadata. Use a new root
when changing source, numerical settings or logging mode. Full logging
(`--full`) should use its own root because of its storage cost.

Per condition, development has 73,728 episodes and up to 2,211,840 decisions.
Final has 147,456 episodes and up to 4,423,680 decisions. Extrapolating from
the earlier 4,320-decision pilot gives roughly 12–16 serial hours for one
development condition and 24–32 hours for one final condition. Both conditions
double each estimate. Compact logging is estimated at 0.5–1 GB per development
condition and 1–2 GB per final condition. Full logging would be roughly 180 GB
and 360 GB per condition. Actual time depends on live retrieval throughput and
worker contention. On the local 8-core, 16 GB host with about 15 GiB free, use
compact logging and start with 2–4 workers, one numerical thread per process.
Workers should use separate, nonoverlapping batch ranges. Unit tests verified
resume and order invariance with stubbed outcomes. Multi-process throughput and
full-trajectory equivalence have not been measured.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
ROOT=research/recommendation/local/stage5b_factorial
.venv/bin/python -B -m research.recommendation.factorial freeze --root "$ROOT"
.venv/bin/python -B -m unittest research.recommendation.tests.test_factorial

# Repeat with --condition homogeneous for the reference.
.venv/bin/python -B -m research.recommendation.factorial run --root "$ROOT" --condition heterogeneous
.venv/bin/python -B -m research.recommendation.factorial summarize --root "$ROOT" --condition heterogeneous

# Optional split across two terminals instead of the single run above.
.venv/bin/python -B -m research.recommendation.factorial run --root "$ROOT" --condition heterogeneous --first-batch 0 --stop-batch 64
.venv/bin/python -B -m research.recommendation.factorial run --root "$ROOT" --condition heterogeneous --first-batch 64 --stop-batch 128

# Held-out commands, only after policy freeze. Repeat for homogeneous reference.
.venv/bin/python -B -m research.recommendation.factorial run --root "$ROOT" --split final --condition heterogeneous --confirm-final
.venv/bin/python -B -m research.recommendation.factorial summarize --root "$ROOT" --split final --condition heterogeneous --confirm-final
```

Six focused tests passed. Coverage included factorial uniqueness and balance,
split isolation, initialization and response-key matching, the policy-state
boundary, probability endpoint stress, compact/full equality with stubbed
outcomes, and atomic checkpoints. Probability stress checks found no exact
saturation. Extreme distance and exposure can produce engagement below 1%,
which should be tracked in development. No benchmark rollouts or final outcomes
were used for these checks.
