# Phase 6 · Context and feature ablations

Phase 6 uses the completed Phase 4/5 factorial development archive as its
protocol. It retrains four LinUCB variants from scratch, evaluates a fixed
action-mixture control, and reuses the matched Full LinUCB and reference
validation episodes only after verification.

| Arm | Active context width per action | Intervention |
|---|---:|---|
| FullLinUCB | 31 | Archived frozen reference for each of three replicates |
| ContextFree | 1 | Constant intercept per arm |
| MatchedMixture | 0 | Training-action histogram per Full LinUCB replicate, with the current mask |
| NoFatigueRecovery | 29 | Remove the two user-level risk and recovery-need values. Retain candidate suitability. |
| NoBehaviour | 19 | Remove seven recent feedback summaries and five missingness indicators. Retain fatigue, recovery need and session progress. |
| NoExposure | 24 | Remove candidate semantic and affective costs, category exposure, global affect valence and arousal, and both exposure-availability flags. Costs remain in reward. |

All trainable variants share the original disjoint LinUCB mean, confidence
bonus, Sherman–Morrison update, initialization, action resolver, and archived
hyperparameters. The single shared code change factors selection from encoding
so the ablations can project both selection and update into their active
feature spaces. The Full computation is otherwise unchanged.

## Reuse, matching and interpretation

Before selecting controls, the verifier checks the catalogue fingerprint,
the scientific Phase 4/5 source fingerprint, versions and numeric thread
environment, exact configuration and seed assignment, cumulative LinUCB
checkpoint histories, checkpoint SHA-256 references, shard identity, matched
episode keys, action counts, and reward consistency. To check the historical
source digest it reverses the one selection-method extraction and excludes
the new Phase 6 modules. It records the original manifest, checkpoint and
shard digests in the Phase 6 manifest. It fails closed on mismatch. Original
files remain read-only. It only reads the Phase 4/5 development artifact
locations. The split manifest digest covers the whole file, while training,
evaluation and reporting use only the training and validation entries.

All four fitted arms follow the same 3,072-episode training order and seeds
per replicate as Full. Milestones are 128, 512, 1,024, 2,048 and 3,072. The
first four receive the existing fixed 16-configuration, three-seed subset.
The final models are frozen before all 512 validation configurations and three
matched seed pairs. The final checkpoint's subset is extracted for the plot.
The eight baselines are shared controls from the archive. Neither their
outcomes nor Full's are recomputed. If one pool is unavailable, all arms
honor the same availability mask. The original reward weights and normalized
hybrid exposure come from the verified manifest. Both exposure definitions are
reported, with backend exposure measured on the exact evaluated trajectory.

Mixture probabilities are computed solely from each Full checkpoint's
92,160 training picks **before** opening validation outcomes. The sampler uses
a separate namespace keyed by replicate, profile, environment and decision
step. It renormalizes target mass over available actions. If the available
target mass is zero, it draws uniformly from available actions and counts the
fallback. The report separates the training target, average mask-adjusted
expected share, realized share, and their two differences. Masks themselves
may respond to earlier actions, so this is descriptive.

Each report gives raw engagement, scalar reward, watch measures, completion,
Like and pass, both exposure pairs, selected/available counts, paired
differences, per-run deltas, and results across all six factor axes. The
bootstrap averages matched seeds within profile, then resamples profiles.
Crossed intervals also resample the three training runs. The shared baselines
are paired with each Full run without treating their trajectories as new
observations. Archived availability is limited to the saved detail sample.
Phase 6 counts availability at every evaluated step for its new policies.

Correlated input groups and policy-mediated histories limit attribution. A
fatigue ablation retains some of the information used by fatigue. A behaviour
ablation retains STM/LTM-related signals and fatigue. An exposure ablation
retains downstream effects of candidate gating, feedback and reward. The
contrasts characterize policies under interventions and cannot isolate
causal importance of individual feature columns.

## Run and resume

From the repository root, use the same single-thread environment as the
archived run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 /usr/bin/caffeinate -is .venv/bin/python -B -m research.recommendation.ablation_experiment --mode development --output research/recommendation/local/phase6_development
```

The command either starts or safely resumes the experiment. It holds one
output lock and refuses changed source, archive digests, or settings. It
prints completed checkpoint and validation-shard progress. Rolling learner
checkpoints publish atomically every 32 episodes by default, and immutable
milestones remain available. A partial checkpoint interval or evaluation
shard restarts on resume. Remove an empty stale `.running` lock only after
verifying that no launcher process remains. Use a fresh path for a new run.
The full run performs 36,864 training episodes, 23,040 final evaluation
episodes, and 2,304 intermediate evaluations. It writes
`PHASE6_ABLATION_ANALYSIS.md`, comparative CSVs, plots, and raw local manifests
and checkpoint/shard artifacts to the output directory.

The smoke uses all three replicate paths with two and four training episodes
and two validation profiles at one seed. It exercises training, freezing,
checkpoint continuation, masking, reuse and reporting. Its Full reference
has the archived full training budget, so smoke scores are not a matched
learning-budget comparison.

## Implementation validation and budget

All **127 research tests** and **102 backend user-state tests** passed. Seven
new focused tests cover feature widths and exclusion, intercept-only update
equivalence, frozen updates, mixture masks, RNG domains, archive rejection,
reward consistency and manifest validation. The full-catalogue smoke verified
15 archived Full LinUCB milestone files and 140 archived validation shards
before reuse. It completed 48 new training episodes, 54 new validation episodes
and 24 new checkpoints. Report links and the mixture normalization totals were
checked from saved artifacts.

The smoke spent 44.7 seconds training and 54.2 seconds evaluating, with
711 MiB peak parent RSS. Scaling those phases separately estimates 16.6
serial hours. Allow roughly **16–20 hours** on the plugged-in M1 Pro for
full checkpoints, reporting and thermal variation. Allow **2–3 GB free RAM**
and **at least 1 GB free disk** for new artifacts. These are estimates.
The full study was not run.

## Multiprocess scheduling

`--workers N` sets the CPU process-pool size. Training tasks are independent
variant/replicate chains. Each chain processes its original episode sequence
and writes its own rolling and milestone checkpoints. Once training completes,
evaluation tasks are individual original validation shards, each with one
writer and a frozen checkpoint or mixture target. The parent verifies the archive
and writes the manifest and final report. Workers reuse a local catalogue copy
and index for all their tasks. They do not write the manifest or query the database.

On macOS, workers spawn rather than fork the initialized numerical runtime.
Set OpenBLAS, OMP and Accelerate/vecLib thread limits to one in the launch
environment. Worker initialization also sets PyTorch intra-op threads to one.
Task scheduling changes neither the seed schedule nor the original
16-profile shard layout. Evaluation merges shards in canonical order.

The output lock, scientific manifest, checkpoint publication and validation
cache keys stay in force. Worker count is an execution setting and is excluded
from the scientific manifest, so an interrupted run started with this launcher
can resume with a different worker count. Outputs made with an older source
fingerprint remain readable and are left intact. Start this launcher in a
fresh directory rather than combining raw outputs from different source
versions.
