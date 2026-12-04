# Phase 2 · Shared reward calculator

For an observed watch ratio q and binary Like L, engagement is
`R = (1 - beta) * q + beta * L`. If Like is unavailable, engagement is
`R = q` and `like_missing` is true. An observed false Like is a valid zero.
The watch ratio must already be bounded in [0, 1].

The scalar reward is `R - lambda_sem * C_sem - lambda_aff * C_aff`. Costs are
the raw Phase 1 semantic and affective saturation values for the selected
canonical ID. The shared runner captures these before asking the simulator
for the response, computes engagement from completed feedback, and then
updates history, STM, LTM and retrieval as before. Failed submissions do
not add reward rows. The reward result has no path back into PolicyState or
reference policy selection.

Beta lies in [0, 1]. Penalty weights are finite, nonnegative, and must have
a finite sum. Engagement and each cost lie in [0, 1]. Scalar reward lies in
[−(lambda_sem + lambda_aff), 1]. Opt-in defaults are beta=0.2 and zero
penalties. These are provisional implementation defaults with no empirical
calibration. Fatigue, recovery features, completion and passes add no reward
terms. Not Interested, variety requests and satisfaction surveys have no
synthetic reward mapping.

Enable logging with `reward_config=RewardConfig(...)` in the runner or use
`--reward --beta 0.2 --lambda-sem 0.1 --lambda-aff 0.1` with the evaluator
or factorial run command. Use a fresh output path or factorial root to keep
prior artifacts intact. Decision records keep all four components and Like
missingness as separate fields. Compact episode records retain their means,
minima and maxima plus the missing-Like count. The manifest records the
weights. Existing independent outcome metrics remain separate. The raw cost
fields can support constrained objectives, and the scalar is available to
later learners without changing the policy interface.

## Verification

```sh
.venv/bin/python -B -m unittest discover -s research/recommendation/tests
.venv/bin/python -B -m unittest discover -s backend/tests/user_state
```

Phase 1 was independently reproduced and committed locally before this
change. Phase 2's tests cover the formula and bounds, missing Likes, zero
penalties, input errors, candidate alignment, timing, deterministic replay,
compact/full logging parity, and absence of reward fields in PolicyState.

The development smoke used the read-only 2,317-video catalogue, factorial
development profiles 100000 and 100001, and the matched environment and quality
seeds 110000 and 120000. It ran 60 steps per policy in each mode. All pre-decision
states, decisions, public feedback and independent outcomes matched exactly
with reward logging on and off. The smoke used beta=0.2 and lambda_sem=lambda_aff=0.1
to exercise both penalties. Likes were observable for every impression.

| Policy | Engagement mean [range] | Semantic cost mean [range] | Affective cost mean [range] | Scalar mean |
|---|---|---|---|---:|
| Relevance | .3560 [0, 1] | .7808 [0, .9874] | .8113 [0, .9938] | .1968 |
| Current | .3560 [0, 1] | .7808 [0, .9874] | .8113 [0, .9938] | .1968 |
| Stable | .4160 [0, 1] | .7792 [0, .9835] | .8168 [0, .9952] | .2564 |
| Recovery | .4133 [0, 1] | .6947 [0, .9728] | .7711 [0, .9949] | .2668 |
| Diverse | .3893 [0, 1] | .7039 [0, .9584] | .7860 [0, .9927] | .2403 |
| Uniform | .4307 [0, 1] | .7730 [0, .9880] | .7970 [0, .9940] | .2737 |

These describe the smoke traces. They were not used to tune weights or
draw conclusions about which policy performs best.
