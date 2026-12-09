# Ataraxia adaptive feed updates

This document covers the transition from the **Next video** button to native paging, two-branch media prefetching, and adaptive cross-session exclusion. The frozen serving policy is the 19-feature NoBehaviour LinUCB Run 1 checkpoint. The backend uses the existing 2,317-video catalogue, STM/LTM, four-pool retrieval, exposure and reward calculations. See the [frozen architecture](../research/recommendation/FINAL_ARCHITECTURE.md) and [policy freeze](../research/recommendation/FINAL_POLICY_FREEZE.json).

## 1. Previous delivery and limitations

The original adaptive screen rendered one video at a time. **Next video** paused playback, flushed watch time, saved a skip if the displayed video was unfinished, uploaded feedback, and requested the next video using the prior decision ID. Replacing the item also replaced the list, so the user could not swipe back through an adaptive session. The old response could include a single alternate media hint drawn from the current pools.

Current-session exclusion prevented repeat displays within a session. A fresh session started with onboarding-based STM and an empty served set, while retaining the user's LTM. Earlier displays, including Likes, were therefore eligible again. With similar preferences and deterministic rankings, the same candidates could recur. An initial isolated audit measured **92.5% average overlap across sessions 2–5** when compared with all earlier sessions for one test user. The broader comparison below used a separate two-user workload.

## 2. Native sliding window

A single vertical React Native `FlatList` uses viewport-height pages, native paging, and indexed item layouts. The list contains committed decisions followed by a loading page. Swiping onto that page triggers advancement. A successful response occupies the same index and appends a new loading page. A response received while the user is browsing history appends without moving their position.

- **Frontier:** Only the newest committed adaptive item can emit adaptive feedback. The client requires a locally recorded impression before advancing. It flushes playback timing, queues an unfinished impression's terminal skip, and waits for the offline queue to drain before the next request.
- **History:** Previously committed pages can play when visible. Historical playback suppresses adaptive impression, watch, skip, completion, and Like changes. It does not request a new decision.
- **Coordination:** The visible index is independent of the committed frontier. `AdaptiveWindow` tracks decision IDs in a map and reserves terminal events in a set. A per-session in-flight guard, generation token, and abort signal coalesce rapid requests and prevent responses from a superseded session from changing the list.
- **Recovery:** Pending uploads and failed advances leave a retry on the loading page. A stale position can offer a fresh session. Empty adaptive responses indicate exhaustion. A balanced fallback delivered during an advance is held until the user chooses it on the loading page.

The backend serializes authoritative work using the user and session state locks. It checks the prior displayed decision and its terminal event, and derives the next decision ID from the session, prior decision and state versions. A retry for the same position and versions reuses the issued decision. The existing ledger and event IDs support idempotent feedback and atomic memory updates. Session closure finalizes a pending displayed impression through the existing feedback path.

## 3. Two-branch speculative media prefetch

When the active frontier player is ready, the native window requests `GET /recommendations/media-hints` separately from the authoritative feed.

| Branch | Hypothetical feedback | Capacity required |
| --- | --- | ---: |
| Low | Immediate pass, zero watch time, no Like | 1 |
| High | Approximately 80% watched, rounded to milliseconds, plus Like | 2 |

Each branch calls the same pure `feedback_transition` used by actual finalization. It predicts the feedback effects on a copy of the session state, treats the active video as served, then calls the frozen policy with the usual retrieval and eligibility rules. Identical video predictions are deduplicated. The endpoint signs at most two media hints and makes read-only database requests. It records no impressions, decisions, rewards, or persistent state changes.

The server checks the snapshot again after scoring. The client accepts a hint only for the active session and decision. At advancement it reuses a URL only if the authoritative result selects the same video, the successor versions and exclusion revision match, and the URL still has more than 30 seconds left. Advancing or leaving the active item cancels pending hint work on the client. Stale or failed hints fall back to the authoritative playback URL.

The server admits one speculation request at a time **per worker**. Hint requests are best effort and are never awaited by authoritative advancement. Mobile holds up to two hint URLs and four recent signed playback URLs. Paused Expo preload players can warm native media with caching enabled. Expo manages media-byte eviction. Cancellation does not guarantee that already-running server work or native downloads stop immediately.

## 4. Adaptive cross-session exclusion

The optional cooldown uses the user's **10 most recent earlier sessions with at least one confirmed display in the policy ledger**. Session start time and session ID give deterministic ordering. An earlier session can contribute confirmed displays while still open. An empty session, a retried registration, an undisplayed decision or a speculative hint cannot add display history. Watch, Like and skip outcomes all receive the same eligibility treatment once the video has been displayed. Historical exclusions stay separate from policy features and memory updates.

The backend tries the complete cooldown first. Current (STM) and Stable (LTM) must each have the configured number of relevant candidates, defaulting to 10. The existing per-pool floor remains `max(0.30, best remaining cosine - 0.15)`. Recovery and Diverse retain their own eligibility and availability rules and may remain partial or empty. If either relevance pool is insufficient, the oldest historical session is dropped first. A video found in several retained sessions stays excluded until its last retained reference is removed. Current-session exclusions are pinned. After relaxation, the normal action mask applies, and an all-empty result produces no decision.

Both request paths call the same exclusion helper. A checksum of the settings and ordered display groups is returned as an exclusion revision. New decisions use the latest history read under the user lock. An already-issued decision keeps its identity on retry. Overlapping sessions can therefore still show a duplicate if both decisions were issued before either display was recorded.

### Algorithm and cost

```text
advance(session, prior_decision):
    flush and acknowledge feedback for the displayed frontier
    fetch the authoritative successor for (session, prior_decision)
    append once if the session generation is still current
    reuse warmed media only when video, versions and history revision match

eligible_pools(STM, LTM, current_served, historical_groups):
    prepare exact cosine scores and sorted ranks for STM and LTM once
    pin current_served
    count each remaining eligible video across historical_groups
    exclude pinned IDs and all IDs with positive historical counts
    while relaxation is enabled and either relevance pool is below target:
        stop if no historical groups remain
        drop the oldest group and decrement its video counts
        release only IDs with zero count and no current-session exclusion
    materialize the four existing pools from the surviving ranks
```

One SQL statement fetches the bounded set of meaningful sessions and their display IDs. PostgreSQL used the existing `policy_display_once` index in the measured fixture. No new tables, migration or index were introduced. With catalogue size *N*, embedding dimension *d*, pool size *K*, *W* historical sessions and *H* returned display IDs, score preparation costs *O(Nd + N log N)*. Worst-case relaxation adds *O(H + WN)* time and *O(H + N)* working space beyond the shared catalogue matrix. Existing final pool generation still includes candidate-to-reference similarity of order *O(NKd)*. Speculation runs up to two independent state transitions and retrievals on the separate hint endpoint. Client decision history grows linearly with session length while the mounted pager window and URL caches stay bounded.

## 5. Controlled experimental results

### Media prediction and latency

The local benchmark used the actual frozen catalogue and checkpoint, isolated PostgreSQL, one 24-impression scripted trajectory per mode and a stub signer. Each mode produced 24 authoritative calls and 23 successor comparisons. Hint latency uses 24 hint calls per enabled capacity. The benchmark tested candidate matching; it did not download or play video.

| Mode | Successor matched a hint | Authoritative call median | Retrieval + state median | Hint call median |
| --- | ---: | ---: | ---: | ---: |
| Legacy single alternate | 2/23 (8.7%) | 36.64 ms | 27.65 ms | — |
| Capacity 0 | 0/23 (0.0%) | 37.59 ms | 28.64 ms | — |
| Capacity 1 | 21/23 (91.3%) | 35.52 ms | 27.28 ms | 41.56 ms |
| Capacity 2 | 23/23 (100.0%) | 34.33 ms | 26.62 ms | 68.90 ms |

Capacity 2 returned two distinct IDs on 9 of 24 hint calls. Its observed hint median was 27.34 ms higher than capacity 1. The authoritative medians vary slightly across modes in this small sequential run. A prediction match identifies a video for which a URL could be reused. It gives no measurement of native cache hits, downloaded bytes or swipe-to-first-frame latency.

### Cooldown comparison

The same frozen catalogue and checkpoint were used for two scripted users with narrow and broad onboarding interests. Each mode ran 12 sessions per user, 24 sessions and 192 impressions in total. Session lengths rotated through 5, 8 and 11. The repeat denominator is the 179 impressions after the two first sessions. A repeat matches any earlier session, including sessions already outside the configured cooldown. Mean relevance is the selected item's score in its selected pool.

| Mode | Cross-session repeats | Previously liked repeats | Mean pool relevance | Engagement reward | Scalar reward | History query median | Retrieval + state median | Authoritative median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Session only | 145/179 (81.0%) | 83 | 0.763 | 0.407 | 0.1894 | — | 25.87 ms | 35.78 ms |
| Strict 5 | 69/179 (38.5%) | 16 | 0.735 | 0.407 | 0.1901 | 0.89 ms | 27.98 ms | 38.02 ms |
| Strict 10 | 8/179 (4.5%) | 1 | 0.730 | 0.407 | 0.1882 | 0.92 ms | 26.99 ms | 36.78 ms |
| Adaptive 10 | 9/179 (5.0%) | 1 | 0.732 | 0.407 | 0.1892 | 0.93 ms | 26.98 ms | 36.57 ms |

Adaptive 10 relaxed in **3/192 decisions (1.6%)** with a mean effective window of **5.42 sessions**. Current and Stable were available on every decision. Recovery was available on 96.4% and Diverse on 97.4%. The history query had a **1.07 ms P95** and authoritative calls had a **41.85 ms P95** for Adaptive 10. These are local backend measurements with a stub signer. No ordinary session exhausted the catalogue. A separate full-catalogue stress case confirmed that relaxing history restored eligibility, and pinning all catalogue IDs as current-session exclusions returned four empty pools.

Scripted engagement was matched across configurations. The comparison measures eligibility changes and their local cost. It provides no estimate of live engagement impact, and the earlier held-out research did not evaluate this cooldown. Local evidence includes the buffer benchmark harness `/tmp/ata-spec-benchmark.py` and cooldown metrics and query plans in `/tmp/ataraxia-exclusion-comparison.json`. Those artifacts were produced by earlier runs.

## 6. Automated verification and parity

| Validation pass | Recorded result |
| --- | --- |
| Native-window implementation | 28 mobile tests passed in the saved run |
| Two-branch prefetch | 132 backend tests passed in the saved run |
| Cross-session exclusion | 130 targeted backend, 128 research and 30 mobile tests passed. Mobile TypeScript and ESLint checks and the Observatory build passed |

The prefetch benchmark reproduced the original selected IDs, features, scores, masks, rewards, STM/LTM and exposure state across all capacity settings. The cooldown benchmark matched commit `c86abf1` with the flag off for candidate lists, relevance floors, feature vectors, action scores and selected IDs. Enabling the cooldown can change candidate eligibility. It reuses the same scoring and feedback calculations for the resulting state and pools.

Tests exercise 100 controller advances with an independent visible index, coalesced requests, stale responses and version checks, deduplication, offline feedback and close ordering, distinct and deduplicated hints, speculative state isolation, meaningful-session history, expiry, oldest-first relaxation, duplicate history membership, narrow relevance, exhaustion and pinned current exclusions. These checks use Node and isolated PostgreSQL fixtures. The 100-advance test exercises request coordination and history, not native gestures.

## 7. Configuration and rollback

| Setting | Default | Effect |
| --- | --- | --- |
| `ATARAXIA_ADAPTIVE_FEED` | Off | `true` enables frozen adaptive delivery. When disabled, progressive delivery uses the balanced feed. |
| `EXPO_PUBLIC_ADAPTIVE_WINDOW` | Off | `1` enables native paging and the separate hint endpoint. When disabled, adaptive delivery retains the Next video control. |
| `EXPO_PUBLIC_ADAPTIVE_MEDIA_BUFFER` | `2` | Client capacity accepts 0–5. Zero disables warming, one runs the low branch, and two or above allows both branches. |
| `ATARAXIA_SESSION_EXCLUSION` | Off | `1` enables cross-session exclusion. When disabled, adaptive delivery uses current-session exclusions. |
| `ATARAXIA_EXCLUSION_SESSIONS` | `10` | Maximum meaningful earlier sessions, 1–100. |
| `ATARAXIA_EXCLUSION_MIN_RELEVANT` | Main pool size, currently `10` | Candidate sufficiency target per Current and Stable pool, 1 through pool size. |
| `ATARAXIA_EXCLUSION_RELAX` | `1` | Set to `0` for a strict historical window. |
| `ATARAXIA_POLICY_CHECKPOINT`, `ATARAXIA_CATALOGUE_PACKAGE` | Frozen repository checkpoint path and local restored catalogue DB | Optional artifact paths. Loading verifies the checkpoint SHA-256 and catalogue fingerprint. |
| `ATARAXIA_OBSERVATORY`, `EXPO_PUBLIC_ADAPTIVE_DIAGNOSTICS` | Off | Use `1` for local Observatory telemetry and development-only client diagnostics, respectively. |

For rollback, change the relevant environment variable before restarting the backend or Expo and start a fresh session to avoid mixing configurations in a trace. Set the buffer to zero to keep swiping with warming disabled. Set the window flag to zero to restore the adaptive button, the exclusion flag to zero to restore session-only eligibility, or the backend adaptive flag to false to return to balanced delivery. No schema rollback is required for these changes. Migration 010 remains a prerequisite for adaptive ledger and state persistence. See the [backend setup notes](../backend/docs/adaptive_feed.md) and [local manual E2E plan](MANUAL_E2E_TESTING.md).

## 8. Source map

| Files | Responsibility |
| --- | --- |
| [Mobile feed screen](<../mobile/src/app/(tabs)/index.tsx>), [window coordinator](../mobile/src/services/adaptive-window.ts) | Native pager, frontier and history, advancement guards and recovery |
| [Video player](../mobile/src/components/feed-video.tsx), [feed client](../mobile/src/services/feed.ts), [diagnostics](../mobile/src/services/adaptive-diagnostics.ts) | Historical playback, native media warming, signed-URL cache and latency events |
| [Interaction queue](../mobile/src/services/interaction-queue.ts), [uploader](../mobile/src/services/interaction-uploader.ts) | Durable event IDs, acknowledgement and delayed session closure |
| [Delivery routes](../backend/onboarding/delivery.py), [adaptive feed](../backend/recommendation/adaptive_feed.py) | Authenticated progressive requests, hint route, authoritative decisions and balanced fallback |
| [State repository](../backend/recommendation/state_repository.py), [migration 010](../backend/migrations/010_recommendation_state.sql) | Shared pure feedback transition, persistent state, locking and confirmed-display ledger |
| [Speculation](../backend/recommendation/speculation.py), [exclusions](../backend/recommendation/exclusions.py) | Hypothetical state evaluation, read-only version checks, historical lookup and relaxation |
| [Four pools](../research/recommendation/four_pools.py), [retrieval](../research/recommendation/retrieval.py) | Exact cosine rank reuse and relevance sufficiency checks |
| [Observatory UI](../observatory/src/main.tsx) | Configured/effective window, exclusions, remaining candidates, relaxation reason and query timing |
| [Mobile regression tests](../mobile/tests/feed.test.cjs), [persistence tests](../backend/tests/test_policy_persistence.py), [exclusion tests](../backend/tests/test_session_exclusions.py) | Coordination, persistence, parity and cooldown edge cases |

## 9. Pending validation

Physical-device testing remains pending. Measure actual swipe-to-first-frame and historical replay latency, native cache hit rate, network bytes, playback interruptions and scroll jank on Wi-Fi, a slow connection and offline recovery. Client diagnostics separate feedback acknowledgement, recommendation requests, media readiness, first frame, URL reuse and failed transitions. Time spent browsing history can inflate readiness measured for an already-fetched successor.

The two-branch policy uses fixed hypotheses and a fixed buffer. Its 23 successor comparisons do not establish a production hit rate. Dynamic buffer sizing, media-byte budgets and realistic concurrency measurements remain future work. Real-user validation is needed to assess the trade-off between reduced repetition and the loss of eligible relevant videos.
