# Frozen Ataraxia recommendation architecture

**Primary policy** is variable-length trained, 19-feature NoBehaviour LinUCB.
Full LinUCB (31 features) and DQN remain research comparators. The selection
uses Phase 6.2 development outcomes and is frozen in `FINAL_POLICY_FREEZE.json`.

## Policy and checkpoints

- Use all three final 3,072-episode checkpoints per architecture for scientific
  comparisons, with equal replicate weight after averaging matched seeds within
  profiles. Run 1 is the predetermined single-checkpoint serving artifact.
  There is no checkpoint ranking or ensemble. Each run saw 202,750–202,780
  transitions and a balanced mix of 10, 30, 60, 100 and 130 interactions.
- Score the first eligible item in each of Current, Stable, Recovery and Diverse.
  Mask empty pools, break ties in that order, allow overlapping membership and
  exclude previously served IDs within the session. End on an empty mask.
  Exact cosine retrieval uses the versioned 2,317-item catalogue and normalized
  1,024D BGE-M3 vectors. Use K=10, relevance floor .30, maximum relevance drop
  .15, minimum semantic distance .10, recovery floor .60, recovery margin .05,
  and the existing outside-Current rule for alternatives.
- Initialize STM and LTM from onboarding category centroids. STM uses ten
  impressions, exponential decay .2 per interaction and Like bonus .5.
  LTM uses normalized EMA with step .02, Like priority, watch threshold .8
  and watch weight .5. Reset STM and served history at session boundaries.
  Retain LTM across sessions.
- Use disjoint LinUCB with exploration .5 and ridge regularization 1.0 in
  training. Freeze arm matrices and disable exploration and updates at serving.
  Compute the masked score from the existing 19-column projection, including
  intercept, fatigue, recovery need, elapsed impressions / 30 capped at one,
  public category and affect exposure, STM/LTM cosine and candidate features.
  The twelve removed behavioural-summary columns are listed in `ablation.py`.
  Feedback still updates memory, fatigue and exposure through existing logic.
- Training reward is .8 × watch ratio + .2 × Like − .2 × semantic cost − .2 ×
  affective cost. When Like is unavailable, engagement is the watch ratio.
  Use normalized hybrid exposure with K=10, decay .2 and alpha .5, combining
  Jensen–Shannon emotion distance with normalized valence–arousal distance.
  Accumulated backend exposure is a secondary diagnostic. Fatigue and recovery
  are policy inputs.
- The frozen DQN comparator has 128 inputs, 48 ReLU hidden units and four outputs.
  It trained with Adam at .001, Smooth L1, discount .95, batch size 32,
  replay capacity 32,768, target sync every 100 updates, and gradient clip 5.
  Epsilon decayed from .8 to .05 over half the scheduled transitions. Exact
  per-run transition counts, seeds, settings and checkpoint hashes are frozen.

## Evidence and limits

At 130 development interactions, NoBehaviour earned .15635 scalar reward per
impression versus .15742 for Full and .13024 for DQN. Full minus NoBehaviour was
+.00107 (95% profile-by-replicate CI −.00073 to +.00266). Full's engagement gain
was +.00132 (CI +.00009 to +.00259). At approximately 92,160 training transitions,
DQN minus Full was −.02698 (CI −.04914 to −.01027). Variable-length NoBehaviour
minus fixed-horizon NoBehaviour was +.00717 at full budget and +.00616 at
matched budget (matched CI −.00272 to +.02195, with the gain concentrated in
one replicate). The leaner policy preserves the configured objective with
fewer inputs and is the frozen selection. These comparisons cover three
training replicates under a synthetic simulator, provisional reward weights
and one catalogue. They do not establish real-user preferences, wellness
benefits or a general limitation of deep RL.

## One-time held-out protocol

The freeze records the model files and hashes, exact protocol, software
fingerprints, development provenance and the reserved split hash. It predates
any held-out evaluation. The launcher verifies the freeze before loading the
512 reserved Phase 4/5 configurations. Profiles use seeds 800000–800511 with
matched environment/quality pairs (810000, 820000), (810001, 820001) and
(810002, 820002) across every architecture and replicate. There are 13,824
130-step trajectories. The shorter 10-, 30-, 60- and 100-step outcomes are
prefixes under the same progress clock. Stage 5B's separate final split is
outside this protocol.

Primary endpoint is scalar reward per impression at 130 interactions.
Compare NoBehaviour with Full and DQN using paired profile means, three
replicates and 2,000 bootstrap draws. Report both profile-only and
profile-by-replicate 95% intervals and each replicate's difference. Shorter
horizons and other metrics are descriptive secondary comparisons. Do not use
held-out results to change features, settings or checkpoint choice.

The launcher writes atomic per-profile shards in
`local/phase62_heldout/`, resumes missing work and seals a completed run.
A failed job resumes with the same frozen protocol. The report and CSVs
are generated locally.

## Backend integration roadmap

Source inspection only. The mobile client uses the progressive
`/recommendations/feed` route in `backend/onboarding/delivery.py`. Its
`FeedSnapshots` caches a 50-item list and paginates it. The list comes from
`PreferenceService.candidates` in `backend/onboarding/service.py`, which
samples eligible media in onboarding categories. The legacy route in
`backend/main.py` also calls the preference service. Interaction batching and
session lifecycle are wired through `backend/interactions/`. Explicit feedback
has separate endpoints and storage in `backend/feedback/`. Offline state and
memory currently have no serving connection to these paths.

1. **Catalogue and model bundle.** Publish a versioned, read-only catalogue
   with canonical ID, annotation and embedding provenance, playback eligibility
   and a separate canonical-ID-to-media lookup. Reuse repository media and
   signed playback checks. Load the frozen Run 1 matrices as a validated
   serving asset and use the existing encoder and masked scorer. Package
   inference independently of training jobs and synthetic dependencies.
2. **Event and state adapter.** Adapt authenticated, deduplicated interaction
   batches to one finalized feedback record per impression. Use canonical
   video duration and consistent millisecond-to-second conversion, distinguish
   missing Like from observed False, and specify late or out-of-order events
   and unlike handling before applying updates. Reuse
   `aggregate_interaction_history` and `build_user_state` from
   `backend/user_state/` for history, fatigue and recovery. Compute the frozen
   hybrid costs and the policy's public category/affect exposure inputs from
   served events and annotations with offline parity fixtures. These exposure
   fields are currently provided by the simulator observation in research.
   Persist per-user LTM and per-session STM, served IDs and versioned cursors
   with idempotent transactional updates and user/session isolation.
3. **Adaptive delivery.** Add a session-aware decision path to the progressive
   feed. Refresh pools from the latest committed state after each interaction.
   Keep prefetch and actual impressions distinct so unused prefetched videos
   never change memory or exposure. Keep signed playback delivery and existing
   balanced sampling as the rollback path. Use request idempotency and
   versioned decisions to handle concurrent refreshes.
4. **Staging and rollout.** Verify exact feature and top-action parity on
   replayed public events, then test session boundaries, missing feedback,
   unavailable media, empty pools, concurrent delivery and worker restarts.
   Shadow the scorer in staging before a gated rollout. Track coverage,
   latency, fallbacks and state freshness. Live outcome validation is a
   separate study. This change does not wire or deploy production code.
