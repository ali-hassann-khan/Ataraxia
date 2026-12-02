# Phase 6.1 · Variable-length validation

Run one 100-step trajectory per frozen policy, replicate, profile and matched
seed pair. Accumulate selected-item metrics at steps 10, 30, 60 and 100.
The prefix is equivalent to early stopping because policy-visible progress
remains completed impressions / 30, capped at one. No policy can observe a
future cutoff. Steps beyond the training horizon are out of distribution.

Eight deterministic 64-profile blocks each balance the six individual
behavioural factor marginals exactly. Prefixes of the block order produce
nested 64, 128, 256 and 512 designs. These smaller subsets need not have
exact pairwise balance. Every profile retains three matched seed pairs.
The two fixed reference policies share those pairs across the three learner
replicates.

Archive reuse checks Phase 4/5 and Phase 6 source fingerprints, matching
checkpoints and seeds, numerical library versions, and the catalogue
fingerprint. The verifier excludes this new module and one editor-added
space on an otherwise blank line. For Phase 4/5 it also reverses the already
documented LinUCB selection extraction and excludes Phase 6 modules.
Every 30-step prefix must match archived metrics before the archive is
reused. Known archived detailed trajectories must match served IDs and
actions. The prefix supplies complete stage telemetry at 30.

An atomically saved 100-step shard covers one policy, replicate and profile
with all three seeds. Rerunning with a larger subset and the same output
path only evaluates missing shards. Each subset has its own comparative
report. A partial shard restarts. The launcher uses four spawned CPU
workers by default. A forced interruption can leave an empty .running lock;
remove it only after verifying all launcher workers have stopped.

At 128 profiles, 5,376 trajectories total 537,600 impressions. A planning
estimate is about 2–5 hours on four M1 Pro workers, with at least 4 GB free
RAM and 1 GB free disk. This estimate is extrapolated from earlier 30-step
throughput and accounts for the cost of longer exposure histories. No execution
or tests were performed for this change.
