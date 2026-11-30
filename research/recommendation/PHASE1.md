# Phase 1 · Observable policy state

The runner now attaches a frozen `SessionObservables` snapshot to the existing
`PolicyState`. Pool membership, action availability, scoring, feedback and
memory updates retain their existing contracts. Legacy snapshot JSON without
`observables` can still be read. The runner can disable feature construction
for matched regression comparisons.

## Schema

The existing step, categories, recent feedback, served IDs, STM/LTM vectors,
simulator category and affect exposure, pools and union scores are unchanged.
The new snapshot carries:

- Fatigue risk, recovery need, carryover fatigue, session and recent watch
  milliseconds.
- Mean watch ratio, pass and completion rates over the latest ten impressions.
  Like rate uses only impressions with an observed boolean, including explicit
  false. `recent_impressions` and `observable_likes` report the denominators.
- Watch-ratio trend is the mean of the latest five minus the preceding five.
  It is available only when all ten ratios are observed. Consecutive passes
  count the trailing run over the entire current session.
- Session progress is completed impressions divided by the known effective
  horizon. Manual mode has no horizon. Undefined rates and progress use null.
  `available_features` identifies available scalar and candidate features.
- One record per canonical candidate ID in the union, with semantic
  saturation, affective saturation, and the backend recovery bonus. Recovery
  suitability is the existing Gemini annotation on the candidate. No computed
  feature changes the pool rankings.

## Compatibility and boundaries

The adapter starts at a fixed UTC epoch and advances by measured watch time
rounded to milliseconds plus one second per completed impression. This is a
deterministic research clock. The backend's time windows and decay operate on
it unchanged. Each completed impression supplies at most one positive watch
event and one skip marker. An unfinished impression uses the mobile skip
classification boundaries at 25% and 75%. Marker events do not add watch time.
Zero-duration passes contribute no watched exposure. Missing watch time is
excluded from duration totals and marks the duration features unavailable.
Current simulator responses always include duration, ratio, pass and completion.
Likes retain their existing optional public boolean. No other explicit feedback
is synthesized.

The adapter calls the backend interaction aggregator through `build_user_state`,
including its fatigue, carryover and recovery need calculations. It passes
candidate-to-history cosine and catalogue affect profiles to the existing topic
and affective saturation utilities and uses the existing recovery bonus helper.
It never receives hidden interests, synthetic quality, private probabilities,
or future responses.

New sessions start with no current-session exposure history. A supplied
prior fatigue and explicit simulated gap enable carryover, which continues
to decay as the session progresses. The playground exposes this as an opt-in
session control, and a user reset clears carryover. Historical saturation does
not cross sessions. Existing Stage 5B rollouts remain single-session without
carryover. The synthetic clock and carryover behaviour have not been validated
against production client event timing or real users.

The Stage 5B artifacts and frozen assignments remain untouched. The source
fingerprint changes with this implementation, so the previous run directory
must not be used to resume runs with the new code.
