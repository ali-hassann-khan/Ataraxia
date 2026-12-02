# Phases 4 and 5 · Masked LinUCB and DQN

Both policies select one of the existing Current, Stable, Recovery and Diverse
pool heads. The shared encoder uses 31 values per available action, including
an intercept, recent observed feedback and availability flags, preference
alignment, public category and affect exposure, and item relevance, affect,
saturation and recovery suitability. Fatigue risk and recovery need appear only
as inputs. Absent heads have zero rows and a false mask. The encoder receives
only the pre-decision PolicyState.

LinUCB fits a separate regularized linear model per action and updates only the
chosen action with the realized scalar reward. The inverse covariance update
uses Sherman–Morrison. The configurable exploration bonus applies during
training. Frozen selection uses the predicted mean.

DQN uses a CPU network with one configurable 48-unit ReLU layer and four
outputs. It flattens the encoded rows and mask. It uses bounded replay, a
separate periodically copied target network, epsilon-greedy action selection,
and Huber loss. Exploration and replay sampling use distinct seeded streams.
The target takes the maximum over available next actions and uses zero
bootstrap for terminal transitions and empty next masks. Ties use the fixed
action order. Both policies reject training updates after freezing.

The shared runner calculates Phase 2 reward from the selected candidate's
pre-decision costs and realized feedback. The default experiment uses
beta=.2 and lambda_sem=lambda_aff=.2, with the existing missing-Like rule.
The primary exposure is normalized hybrid (K=10, gamma=.2, alpha=.5).
Evaluation logs backend accumulated exposure on the same trajectories.
Reward and learner hyperparameters are provisional and configurable.

## Execution and artifacts

Run from the repository root with the local research environment, restored
PostgreSQL catalogue, NumPy and CPU PyTorch (tested with 2.5.1).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m research.recommendation.learn_experiment \
  --mode development --train-episodes 128 --eval-profiles 32 --eval-seeds 3 \
  --output research/recommendation/local/phase45_development
```

Use `--mode smoke` with a fresh output directory for four training episodes
per learner and two evaluation profiles at one seed. Training profiles use
a separate seed namespace and a reproducibly shuffled subset of the same
behavioural factor grid. Evaluation uses only the named development seed
triples. All ten arms receive matched profiles, configurations and simulator
seed triples. Both learners are frozen before evaluation. Uniform retains its
reference action sampling.

The entry point validates settings and the local catalogue, runs the focused
tests, trains, freezes, evaluates, and writes the report. The manifest records
source and catalogue fingerprints, exact profile assignments, seeds, feature
order, configs, package versions and CPU thread settings. Each `.pt` holds
learner state and training history. DQN includes optimizer, replay, target
network and RNG states. Curves, raw evaluation decision and episode records,
paired summaries, and SVG plots are saved alongside the checkpoints.
Profile-clustered uncertainty is shown for at least eight evaluation profiles
and conditions on the matched environment/quality seeds.

Resume with the same command plus `--resume`. Model checkpoints publish at
episode boundaries, every four episodes by default. An interruption may
replay episodes since the last checkpoint. Evaluation restarts if interrupted
and is published atomically. Resume rejects different settings, catalogue,
or source. One process at a time owns the output directory. If a forced kill
leaves a stale `.running` directory, verify there is no experiment process
before removing the empty lock directory. Use a fresh path for a new run.

## Smoke findings

The end-to-end run used the 2,317-video local catalogue, four training
episodes per learner (120 decisions each) and two development evaluation
profiles of 30 steps each per arm. All 115 research tests and 102 backend
user-state tests passed. Focused tests covered the shared encoder, separate
seed domains, action masks, target masking, terminal and empty-mask targets,
selected-action LinUCB updates, frozen policies and exact checkpoint
continuation. Resuming the completed CLI run recognized the existing report.

| Arm | Watch ratio | Hybrid semantic / affective | Backend semantic / affective | Engagement | Scalar |
|---|---:|---|---|---:|---:|
| Uniform | .530 | .564 / .644 | .773 / .797 | .431 | .189 |
| Rule adaptive | .494 | .556 / .661 | .726 / .754 | .402 | .159 |
| LinUCB | .491 | .606 / .744 | .715 / .763 | .399 | .129 |
| DQN | .497 | .591 / .705 | .749 / .788 | .405 | .145 |

DQN minus LinUCB was +.007 watch ratio and +.016 scalar in this smoke.
DQN lowered both hybrid costs but raised both backend costs compared with
LinUCB. On the configured scalar both learners were below Uniform and Rule
Adaptive. DQN selected Stable 41 of 60 times and no Recovery. LinUCB selected
Current 35 times, Diverse 12, Stable 11 and Recovery 2. Neither learner had
a fallback. See the saved report for every baseline, Like, pass and completion
rates, seconds, and paired differences. At two profiles no interval is
reported, and this pilot does not establish a DQN advantage.

LinUCB's mean training scalar was .194 in the first half and .173 in the second.
DQN was .193 and .200 respectively. DQN made 89 optimizer updates, with
episode-mean Huber loss from .0622 to .0867 and final training epsilon .74.
The curve reflects changing profiles and an early exploration regime.
Convergence and stability across model initializations remain untested.

Measured phase timings on the local Mac were 4.5 seconds LinUCB training,
4.8 DQN training, 20.5 evaluation, and 32.2 total including validation.
Peak parent process RSS was about 735 MiB. Extrapolation to 128 training
episodes per learner and 32 evaluation profiles crossed with three matched
seed pairs is about 21 minutes; allow 20–30 minutes on AC power. Increasing
replay and feature buffers will raise memory above the smoke. Use a single
CPU process with one numerical thread and budget roughly 2 GB free RAM and
100 MB of output space as planning estimates. Run-to-run variability,
longer training dynamics, and the cross-profile uncertainty in the larger
development benchmark remain open. No final profiles or Stage 5B outcomes
were used to train or tune the learners.
