# Phase 4/5 · Full-factorial learning protocol

This entry point extends the earlier 128-episode experiment. It uses the same
simulator, reward, features, retrieval, model architectures and reference
policies. It runs on the read-only local catalogue.

## Design

The manifest enumerates the same 4,096 distinct six-axis configurations
used by the Stage 5B factorial generator. Seed 5510 shuffles the labels
of each axis and assigns configurations to eight 512-row blocks. The first
three axes' relabelled levels sum modulo four. The other three sum modulo
two. The cross of those labels defines the block. Randomly choose six for
training, one for validation, and one for held-out configuration testing,
then shuffle rows within each split. This gives exact marginal and pairwise
balance in each split. Every ordered pair of levels appears 192 times in
training and 32 times in each of validation and held-out. Higher-order
combinations within each split are constrained by the block structure.

Each independent run trains a fresh LinUCB and DQN on all 3,072 training
configurations once, in the same run-specific shuffled order. Each
configuration is a new profile with a 30-impression horizon. Run index r is
zero-based. Profile IDs start at `400000 + 10000*r`; environment and quality
pools start at `500000 + 10000*r` and `600000 + 10000*r`. Each full run uses
32 environment seeds and 32 quality seeds, each used 96 times, with
independently shuffled assignments. Profile seeds, seed scheduling, and DQN
initialization vary across runs. The sampled configuration set is shared.
Validation uses profiles 700000–700511 and matched environment/quality pairs
(710000,720000), (710001,720001), (710002,720002). The held-out namespace
starts at 800000, with environment and quality pools starting at 810000 and
820000. It is reserved in the manifest. This executable has no held-out
evaluation path. None of these evaluations use Stage 5B's final archives.

Training proceeds cumulatively through episodes **128, 512, 1,024, 2,048,
3,072**. DQN keeps its network, target, optimizer, replay and RNG state
between milestones. LinUCB keeps the fitted disjoint arms. Each checkpoint
is frozen for evaluation only. Both learners train on normalized hybrid
exposure (K=10, gamma=.2, alpha=.5) using the Phase 2 reward. Evaluation
uses the same reward and records both exposure definitions.

## Provisional training scale

- DQN keeps its one-hidden-layer CPU architecture, batch size 32, target
  update interval 100, and discount .95. It now uses a 32,768-transition
  buffer. This covers about 1,092 episodes when full, rather than the entire
  3,072-episode run. Older transitions expire.
- Epsilon decays from .80 to .05 over the first 46,080 training transitions
  (half the full budget) and stays at .05 thereafter. This spreads exploration
  over more configurations. It does not guarantee equitable action coverage.
  Reported action counts use the actual number of available steps per pool as
  the denominator. LinUCB retains exploration .5 and regularization 1.
- Each learner/run has 92,160 transitions. DQN starts updating at transition
  32 and is expected to make 92,129 optimizer steps. The three runs allow
  inspection of stability across both training orders/users and DQN weight
  initialization. They do not isolate initialization from trajectory effects.

## Evaluation and resume

The intermediate checkpoints are evaluated on the first 16 fixed validation
configurations with all three seed pairs. The final checkpoint evaluates all
512 configurations and also reports the same intermediate subset for learning
curves. The eight baselines are Current, Stable, Recovery, Diverse, Uniform,
SemanticGreedy, CombinedGreedy and RuleAdaptive. Seeded Uniform is reproducible.
All baseline episodes use identical conditions across learner runs and are
computed once. The early baseline shard is reused during full validation.

The report includes all engagement and cost metrics, selected/available action
counts, fallback counts, training loss and checkpoint curves. Its conditional
intervals bootstrap profiles after averaging matched seed differences within
profile. Its crossed intervals also resample runs. Both condition on the three
seed pairs. Three runs provide limited precision for the run component.

From the repository root, with the existing PyTorch research environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 /usr/bin/caffeinate -is .venv/bin/python -B -m research.recommendation.learn_factorial --mode development --output research/recommendation/local/phase45_factorial_development --resume
```

The same command starts a new output directory or resumes an identical
manifest. It takes a single output lock. On a forced kill, remove a stale
empty `.running` directory only after verifying the previous process has
exited. It atomically saves the current learner state and cumulative episode
metrics every 32 episodes by default. The checkpoint boundary can be adjusted
with `--checkpoint-every`. A mid-interval interruption may repeat up to 31
episodes. Immutable milestone checkpoints coexist with the rolling checkpoint.
Validation shards publish atomically and are skipped on resume when they
match the current manifest and model identity. An interrupted shard reruns.
Each shard contains all episode outcomes and detailed decisions for its first
profile/seed pair. `manifest.json`, `splits.json`, `summary.json`, charts and
`report.md` live in the output directory. Changing configuration or code
requires a fresh output path. No benchmark should be resumed from an old
Phase 4/5 or Stage 5B output directory.

The full plan comprises 18,432 training episodes and 22,656 validation
episodes. Validation consists of 12,288 cached baseline episodes, 9,216 final
learner episodes, and 1,152 intermediate learner episodes. The smoke plan
uses milestones 2 and 4, two validation configurations and one seed pair.

## Implementation validation and local runtime

All 120 research tests and 102 backend user-state tests passed. Focused
checks covered exact split balance and seed isolation, continuing training
after evaluation freeze, cache reuse and key validation, action masks, and
profile/run uncertainty. The full-catalogue smoke completed all three
replicates, producing 12 checkpoint evaluations, 24 training episodes and
34 evaluation episodes (including both baseline shards). Each DQN completed
89 optimizer updates. Baseline shard 0 was reused. The completed-run resume
command recognized the existing report.

The local smoke took 54.1 seconds (21.7 training, 30.0 validation, plus
tests and overhead) and used about 716 MiB peak parent RSS. Scaling its
training and validation rates separately gives about 10.2 serial hours.
Budget 10–14 hours on AC power to allow for larger replay checkpoints,
longer-run contention and thermal effects. Budget 2–3 GB of free RAM and
at least 2 GB of disk. The latter is primarily for the immutable DQN
milestones and a temporary checkpoint during atomic publication. These
are planning estimates. The full-scale run was not executed.

The smoke used the provisional full-run epsilon schedule, so it only checks
the pipeline and early exploration. Two validation profiles and four training
episodes per learner do not support an algorithm comparison. Three full-run
replicates would still provide a coarse estimate of training-run variability.
