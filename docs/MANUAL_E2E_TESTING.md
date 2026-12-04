# Ataraxia manual end-to-end testing

Use the isolated local Supabase stack and disposable test accounts. Keep the frozen checkpoint, catalogue and parameters fixed across runs. This plan records expectations. All results are blank for the tester.

## Setup and evidence

From the repository root, prepare a fresh local stack once. Skip initialization and import if the dedicated database already has migration 010. The import expects a fresh database. Leave the catalogue source PostgreSQL running on the Unix socket at `/tmp:5432`. Start Docker first.

```bash
cd /Users/alihassan/Projects/Ataraxia
command -v supabase >/dev/null || brew install supabase/tap/supabase
mkdir -p "$HOME/.local/share/ataraxia-manual"
cd "$HOME/.local/share/ataraxia-manual"
test -f supabase/config.toml || supabase init
supabase start
cd /Users/alihassan/Projects/Ataraxia
bash scripts/prepare_manual_adaptive_db.sh
```

The launcher verifies the pinned checkpoint and 2,317 × 1,024 catalogue. It uses local auth and database ports 54321 and 54322. Media playback uses signed reads against the configured S3 bucket. Redact tokens, signed URLs, user data and access keys from evidence. Open local Supabase Studio or its mail viewer if signup requires confirmation. Use the URLs printed by `supabase status` without copying its credentials into the run log.

Run in three terminals.

```bash
cd /Users/alihassan/Projects/Ataraxia
ATARAXIA_OBSERVATORY=1 .venv/bin/python -B scripts/manual_adaptive_backend.py --lan
```

```bash
cd /Users/alihassan/Projects/Ataraxia/mobile
curl -fsS http://127.0.0.1:8000/health
export EXPO_PUBLIC_API_URL="http://$(ipconfig getifaddr en0):8000"
./node_modules/.bin/expo start --lan --clear
```

```bash
cd /Users/alihassan/Projects/Ataraxia/observatory
npm ci
npm run dev
```

Open http://127.0.0.1:5173 on the Mac. Put the phone on the same trusted Wi-Fi. Sign out of any cached account and create two fresh local accounts, A and B, with distinct onboarding categories present in the catalogue. Record git revision, OS, device, network and local time zone. For each case retain anonymized profile, session, decision and interaction IDs as appropriate. Use the app's **Next video** in adaptive mode. Swipe pagination belongs to the balanced feed. Record blocked prerequisites separately from failures.

### Read-only database inspection

Run on the Mac. Replace the example UUID with the selected session ID from the local Observatory or session registration. For tests involving two profiles, collect results separately. Each query block runs inside a read-only transaction.

```bash
psql -X -v ON_ERROR_STOP=1 'postgresql://postgres:postgres@127.0.0.1:54322/postgres'
```

```sql
\set sid '00000000-0000-0000-0000-000000000000'
BEGIN READ ONLY;

-- Q1. Schema and session lifecycle
SELECT to_regclass('public.policy_decisions'), to_regclass('public.policy_sessions'),
       to_regclass('public.policy_users'), to_regclass('public.user_video_feedback');
SELECT s.session_id, s.started_at, s.ended_at, p.closed_at, p.version,
       p.state->'categories' AS onboarding, p.state->'count' AS finalized,
       p.state->'served' AS served, p.state->'fatigue' AS fatigue,
       p.state->'prior' AS carryover
FROM sessions s LEFT JOIN policy_sessions p USING(session_id)
WHERE s.session_id=:'sid'::uuid;

-- Q2. Decision ledger and reward check
SELECT decision_id, video_id, action, session_version, user_version, policy_version,
       recommended_at, display_event, terminal_event, finalized_at,
       jsonb_array_length(features) AS width, features, semantic_cost, affective_cost,
       feedback, reward, (reward->>'scalar_reward')::float8 -
         ((reward->>'engagement_reward')::float8 - .2*semantic_cost - .2*affective_cost) AS residual
FROM policy_decisions WHERE session_id=:'sid'::uuid ORDER BY recommended_at, decision_id;

-- Q3. Raw feedback and Like state
SELECT interaction_id, video_id, event_type, occurred_at, received_at, watch_duration_ms,
       metadata->>'decision_id' AS decision_id, metadata->>'feed_strategy' AS strategy
FROM interactions WHERE session_id=:'sid'::uuid ORDER BY occurred_at, received_at, interaction_id;
SELECT f.video_id, f.is_liked, f.updated_at
FROM user_video_feedback f JOIN sessions s USING(user_id)
WHERE s.session_id=:'sid'::uuid AND f.video_id IN
      (SELECT video_id FROM interactions WHERE session_id=:'sid'::uuid);

-- Q4. Memory and exposure. Use fingerprints to compare snapshots without dumping vectors.
SELECT s.version, u.version AS user_version, s.state->'category' AS category_exposure,
       s.state->'affect' AS affect_exposure, s.state->'watch_ms' AS watch_ms,
       jsonb_array_length(s.state->'recent') AS stm_window,
       md5((s.state->'stm')::text) AS stm_digest,
       md5((s.state->'onboarding')::text) AS onboarding_digest,
       md5(u.ltm::text) AS ltm_digest, jsonb_array_length(u.ltm) AS ltm_width
FROM policy_sessions s JOIN policy_users u USING(user_id) WHERE s.session_id=:'sid'::uuid;
COMMIT;
```

## Test cases

**Priorities:** P0 protects data integrity and basic operation, P1 validates recommendation and telemetry correctness, P2 covers diagnostics and usability. Record expected versus actual for the app, database and Observatory separately when they disagree.

### E2E-01 · P0 · Registration, login and onboarding

- **Preconditions:** Fresh account email in local auth, mobile points to the LAN backend.
- **Steps:** Register A. Complete email confirmation if prompted. Attempt login with an incorrect password, then the correct one. Open interests, try Continue with no selection, select an eligible category and continue. Restart the app and verify the saved selection.
- **Expected app:** Invalid credentials fail cleanly. Continue requires a valid selection. Saved interests appear on return.
- **Expected backend / DB:** One local auth account and preferences for the selected category IDs. Session registration uses an authenticated UUID. Verify preferences through the app and Q1.
- **Observatory:** Anonymized profile appears after directory refresh. No email or account identifier is shown.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-02 · P0 · Cold start, relevance and initial decision

- **Preconditions:** A opens a new session with a saved eligible category. Observatory live.
- **Steps:** Open feed. Capture the first adaptive response and inspect its decision before tapping Next. Repeat with B and a different saved category. Record the Current and Stable candidates for both.
- **Expected app:** One video for `frozen_linucb_run1`, with playable metadata and a Next control. Category alignment is a ranking signal, not a category quota.
- **Expected backend / DB:** Q1/Q4 show a new STM initialized from onboarding, and LTM initialized from onboarding only for a first-time policy user. Q2 has a decision before feedback. Display and finalization are separate.
- **Observatory:** First pre-decision progress and exposure are zero. Inspect relevance, mask, selected head and decision ID.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-03 · P1 · Playback, scrolling, preload and latency

- **Preconditions:** Reachable signed media. Record device and Wi-Fi quality.
- **Steps:** Time feed request to playable frame. Pause, resume and tap Next five times. Observe preview or preload hints and compare cold and warm timings. Run E2E-15 to exercise balanced feed swipes.
- **Expected app:** Playable media and responsive controls. Adaptive advances after feedback. Balanced swipes page through unique loaded items.
- **Expected backend / DB:** A media hint may point to a different video than the next decision. Hints produce no decisions, display events or memory updates. Inspect Q2/Q3 before and after Next.
- **Observatory:** Record time to first frame externally. Compare API, retrieval-plus-state and scoring durations separately. Record median and range without imposing a pass threshold.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-04 · P0 · Watch and immediate pass

- **Preconditions:** Two playable adaptive decisions.
- **Steps:** Play the first for several seconds and tap Next before the end. On the second tap Next as soon as playback is ready and before measurable watch progress. Confirm actual watch chunks in Q3.
- **Expected app:** Each Next advances once. A very short real watch may register positive duration.
- **Expected backend / DB:** Q3 records display, optional watch chunks and skip under the same decision ID. For skips use the greater of summed chunks or skip total. Ratio is bounded by one using canonical duration. A zero ratio is an immediate pass. Each decision finalizes once.
- **Observatory:** Compare durations, ratios, departure classification and rewards.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-05 · P0 · Completion and loops

- **Preconditions:** Short playable clip. Stay foregrounded.
- **Steps:** Let it reach playToEnd, allow a loop, then tap Next. Compare Q2/Q3 before and after Next.
- **Expected app:** Completion occurs on playback end. Automatic looping can emit rewatch.
- **Expected backend / DB:** Completion finalizes after positive correlated watch time is available. Rewatch and additional completion uploads do not add a second reward or state update. A completion flag does not require recorded ratio to equal one.
- **Observatory:** One finalized completion with watch duration and an unchanged reward through replay.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-06 · P0 · Like, Unlike and late feedback

- **Preconditions:** Playable clip with enough time to act before completion.
- **Steps:** Like during playback and tap Next. On another clip Like then Unlike before Next. On a completed clip toggle Like after Q2 shows finalization, while the clip is still visible.
- **Expected app:** Heart follows the latest action and survives refresh of feedback.
- **Expected backend / DB:** Q3 shows chronological Like/Unlike and current persistent feedback. Q2 uses the latest eligible toggle by terminal time. Late toggles cannot rewrite a finalized reward.
- **Observatory:** Compare finalized Like indicator with current mobile heart state. They can differ after a late toggle.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-07 · P1 · Consistent category preference

- **Preconditions:** Record target category A and Q4 baseline.
- **Steps:** For 15 displayed decisions watch target-category items substantially, Like several before finalization and pass other categories quickly. Record category, ratio and Like per decision. Extend the run if target items are rare and record the imbalance.
- **Expected app:** New candidates arrive after feedback. No required action mix or target frequency.
- **Expected backend / DB:** STM uses the latest ten impressions, decay .2 and watch ratio plus .5 for Like. LTM updates only on qualifying positive feedback. For unliked watches below .8, or zero watch, the LTM digest stays unchanged even though the user version advances.
- **Observatory:** Compare STM and LTM drift, category exposure, pool composition and scores over time.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-08 · P1 · Behavioural interest switch mid-session

- **Preconditions:** E2E-07 complete, and at least two categories observed.
- **Steps:** Without editing onboarding, choose another observed category as target. Watch and Like that category when served, and pass the former target for the next ten to fifteen decisions. Compare before and after Q4.
- **Expected app:** Session continues under the same session ID.
- **Expected backend / DB:** Recent positive feedback replaces earlier contributions as the STM window rolls. LTM incorporates only gated positive evidence with step .02. Onboarding snapshot stays fixed. Exact change depends on clips seen.
- **Observatory:** Compare drift, Current and Stable heads and category exposure before and after. Slow rank movement with correct inputs is a policy finding.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-09 · P1 · Pools, eligibility and action selection

- **Preconditions:** Live telemetry retained. Collect at least five decisions, including an empty pool if one occurs.
- **Steps:** Expand all pools, record heads, masks and scores. For each decision compare selected score with maximum available score and compare video with the selected head. Compare candidate IDs with Q1 served prefix and Q2.
- **Expected app:** Selected item plays and agrees with the ledger.
- **Expected backend / DB:** Current uses STM and Stable uses LTM. Each pool has at most ten. Served IDs are excluded. Recovery and Diverse are outside Current and STM-relevance gated at max(.30, best STM relevance minus .15). Diversity distance minimum is .10. Recovery suitability is at least .60 with improvement over the mean suitability of the Current pool strictly greater than .05. Empty pools are masked. Exact score ties choose the first available action in Current, Stable, Recovery, Diverse order. Rounded UI scores can appear tied.
- **Observatory:** Check all four pools, exact scores from local SSE if needed, mask, selected action and head. Eligibility attributes omitted by the UI require source/catalogue evidence before calling a failure.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-10 · P1 · Repeated passes and prolonged exposure

- **Preconditions:** Active adaptive session. Record fatigue before testing.
- **Steps:** Perform ten rapid passes and record actual ratios. Then continue past 30 finalized impressions with substantial watches, noting same-category and mixed-category stretches. Compare decisions before and after each stretch.
- **Expected app:** Feed remains responsive. No mandatory Recovery selection or minimum fatigue increase.
- **Expected backend / DB:** Zero-ratio passes contribute no positive STM weight or LTM update. Exposure accumulators decay with retention .8 and add ratio-weighted category/affect. Hybrid costs use recent finalized impressions including passes. Progress uses finalized count divided by 30, capped at one. Recovery need equals fatigue risk in the current mapping.
- **Observatory:** Track pass streak through feedback, fatigue, recovery, progress, semantic/affective costs and the category/emotion accumulators. Compare Q1/Q4. A flat or weak response with valid state can warrant tuning investigation.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-11 · P0 · Reward and exact feature inputs

- **Preconditions:** Finalized liked, unliked and pass decisions with live telemetry.
- **Steps:** Select each decision and its selected arm. Compare named inputs in order to Q2 using raw SSE precision. Independently compute engagement from Q2 feedback and reward from stored costs. Compare chart values.
- **Expected app:** Reward processing does not block a normal next request after finalization.
- **Expected backend / DB:** Nineteen finite selected inputs, one immutable pre-decision row. Engagement = .8 × ratio + .2 × Like; if Like is missing, engagement = ratio. Scalar = engagement − .2 × semantic cost − .2 × affective cost. Q2 residual is zero within floating-point tolerance. Costs come from before the impression.
- **Observatory:** Check engagement, both penalty charts, scalar, pre/post state and action inputs. Historical records only restore the selected vector.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-12 · P0 · Close, reopen, LTM and carryover

- **Preconditions:** A has nonzero fatigue and LTM drift. Keep one displayed decision pending.
- **Steps:** Use normal app exit or sign out, allowing queued uploads to finish. Verify closure. Sign back in after a short gap. Repeat with a longer gap, ideally approximately 30 minutes, recording closing risk and time each run.
- **Expected app:** A fresh adaptive session loads. Pending feedback drains before queued close when connectivity permits.
- **Expected backend / DB:** Pending displayed impression finalizes at close. Q1 shows `closed_at` and a fresh session with count zero, empty served list and reset STM. Q4 LTM persists. Carryover base decays by half per 30 minutes from prior closing fatigue, and contributes .2 to combined fatigue. Compare normalized carryover against the prior risk because close risks may differ.
- **Observatory:** Compare older inactive history with new active session, initial fatigue and STM/LTM drift.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-13 · P0 · Duplicate decision and event replay

- **Preconditions:** Local authenticated HTTP inspector or proxy. Keep credentials local. Use controlled replay of exact captured requests.
- **Steps:** Replay the same next-decision GET twice before display changes state. Replay an identical interaction batch twice with the original event IDs. On a separate disposable session attempt to advance before the displayed decision finalizes.
- **Expected app / HTTP:** Duplicate reads reuse the same pending decision for the same state. Pending or stale advance returns 409. UI can retry after valid feedback.
- **Expected backend / DB:** Same decision ID, same event IDs and one reward. Q1/Q4 count and versions do not increment twice. Q2/Q3 show no duplicate ledger or raw rows.
- **Observatory:** Decision retries may be logged separately. Exactly one corresponding display and finalization.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-14 · P0 · Offline recovery and concurrent sessions

- **Preconditions:** A on two devices or isolated clients. Reset test accounts independently if needed.
- **Steps:** With one displayed clip ready, disconnect client 1, record Like and tap Next. Reconnect and retry. In client 2, independently display and finalize an item while client 1 also advances. Record both session IDs and test an old cursor from either session.
- **Expected app:** Offline progress is deferred. Upload retry preserves event IDs. Each client can continue after feedback is accepted, or receives an explicit stale-state response.
- **Expected backend / DB:** Distinct session state and served lists, serialized shared LTM versions, no double finalization. A stale cursor cannot apply feedback to the other session.
- **Observatory:** Two sessions under the same profile. Compare events and per-session progress. Delayed telemetry follows committed uploads.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

### E2E-15 · P1 · Balanced fallback, unavailable media and backend outage

- **Preconditions:** Disposable sessions. Start the normal local launcher. Have an HTTP inspector for local requests and temporary env overrides.
- **Steps:** Request the progressive endpoint without `session_id` to inspect balanced pagination. For an unavailable-media case, request but do not display an adaptive decision. Use the local fixture commands below on its video, then retry the exact GET before restoring the row. Separately stop the local API while the app is open, then restart and retry.
- **Expected app / HTTP:** Balanced response has strategy `balanced_random_metadata_v1`, cursor pagination and no adaptive decision ID. Unavailable media is skipped for another eligible choice or reaches an explicit fallback/exhaustion path. An outage shows an error and queued feedback can retry. If the fault-injection harness is unavailable, mark that subcase blocked.
- **Expected backend / DB:** Balanced feed never creates frozen decision rows. No adaptive display or reward for a failed signing attempt. Existing committed state survives restart.
- **Observatory:** Inspect fallback reason where emitted and compare with backend logs. After restart, persisted decisions remain inspectable while volatile telemetry resets.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

Unavailable-media fixture for E2E-15. Use the same isolated `psql` connection.
Replace the video ID with the pending decision's ID. Revoke media eligibility
by clearing its hash only if the local schema permits it. Restore immediately
after the GET. A constraint rejection leaves the row unchanged and blocks
this injection method.

```sql
\set vid 'REPLACE_WITH_VIDEO_ID'
SELECT media_sha256 AS original_hash FROM public.videos
WHERE video_id=:'vid' AND availability='s3_verified' \gset
UPDATE public.videos SET media_sha256=NULL WHERE video_id=:'vid';
-- Retry the pending decision GET from the separate HTTP client now.
UPDATE public.videos SET media_sha256=:'original_hash' WHERE video_id=:'vid';
```

A request without a session ID is the balanced control. To isolate a fallback,
compare it with the retry of the now-unavailable pending adaptive decision.
The normal signer returns 404 for the invalid reference, and the progressive
route can return balanced delivery for this case. Check server logs even if
the specific fallback does not emit a timeline row.

### E2E-16 · P1 · Observatory access, presence and synchronization

- **Preconditions:** Profiles A and B, one active foreground feed, another closed or idle.
- **Steps:** Open Observatory on Mac, search by alias, toggle All/Online/Offline, select each session and a historical decision. Background A for at least 50 seconds, then foreground it. Disconnect and reconnect the local backend during a live view. From the phone browser request the LAN backend's `/observatory/profiles`.
- **Expected app / dashboard:** Directory polls about every four seconds. Foreground heartbeats arrive about every 15 seconds. Open sessions go inactive after 45 seconds without activity. A disconnected stream is labeled separately. LAN inspection returns 403. No sensitive identity fields are displayed.
- **Expected backend / DB:** Directory and history reads do not change policy state. Q1–Q3 agree with displayed timestamps, IDs and rewards. Worker restart clears live details, not persisted history.
- **Observatory:** Verify profile counts, last active, session status, ordered recommendations/displays/feedback, history, chart and video preview. Late uploads can delay updates. Full pool and score telemetry only exists in the worker buffer.
- **Actual:** ______ **Pass/Fail:** ______ **Bug notes:** ______

## Triage and reporting

| Evidence | Classification |
|---|---|
| Wrong session ownership, LAN dashboard access, duplicate finalization, cross-user LTM, unexplained missing ledger or inconsistent decision IDs | Implementation bug |
| Masked action selected, wrong pool head, served item repeated, invalid feature dimension, reward residual, invalid state progress or pre/post timing | Implementation bug |
| Valid ranking but weak category alignment, slow interest shift, repetitive content, few Recovery items, high costs or low reward | Potential algorithm or hyperparameter issue. Preserve parameters and collect comparable traces |
| Network delay, missing signed media permissions, unavailable device or missing fixture | Environment blocker until independently reproduced |
| Limited historical fields or vanished volatile telemetry after restart | Expected observability limit unless a persisted record is missing |

### Bug report template

```text
Title:
Test ID / priority:
Classification:
Build / device / OS / network:
Local run timestamp and time zone:
Anonymized profile / session ID / decision ID / event IDs:
Preconditions:
Steps to reproduce:
Expected app / backend / Observatory:
Actual app / backend / Observatory:
Reproducibility (count / attempts):
Evidence (redacted screenshots, timings, Q1–Q4 output, HTTP status):
Impact and workaround:
```

## Implementation references

- Backend flow and persistence are in [adaptive_feed.py](../backend/recommendation/adaptive_feed.py), [state_repository.py](../backend/recommendation/state_repository.py) and [migration 010](../backend/migrations/010_recommendation_state.sql).
- Policy checks use [retrieval.py](../research/recommendation/retrieval.py), [learning.py](../research/recommendation/learning.py), [ablation.py](../research/recommendation/ablation.py) and [reward.py](../research/recommendation/reward.py).
- Playback and queue contracts are in [the mobile integration notes](../mobile/ADAPTIVE_FEED_CHANGES.md). Observability scope is in [the Observatory README](../observatory/README.md).
