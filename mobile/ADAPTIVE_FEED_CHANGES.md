# Adaptive feed client

## Delivery and playback

The feed screen registers an authenticated interaction session before calling
GET /recommendations/feed with session_id. Balanced delivery retains cursor
pagination, deduplication, near-end loading and signed playback lookup. The
adaptive response contains one video, a decision_id, a strategy, initial_playback
and optionally a media_preload hint. FeedClient caches signed URLs with expiry.
FeedVideo can prepare the hinted media on a paused player. The hint emits no
interaction events and the backend may select another video.

The adaptive screen uses **Next video** to advance. It pauses playback, flushes
watch time, persists a skip for an unfinished displayed impression, flushes the
interaction queue and requests the next item with after set to the prior
decision UUID. An empty result indicates exhaustion. A pending terminal event
can produce HTTP 409. Retries must preserve the session and decision IDs.
The backend verifies session ownership, uses versioned state and the frozen
19-feature Run 1 scorer, and selects again after finalized feedback.

## Events, offline handling and sessions

The player emits an impression when visible and ready, watch-duration chunks,
completion on playToEnd, and rewatch on loop restart. The screen correlates
these and skip, Like and unlike events with the displayed candidate. It attaches
decision_id for adaptive items and feed_strategy when supplied by the server.
The per-user AsyncStorage queue preserves event IDs and metadata across upload
retries. The uploader registers sessions, posts batches and acknowledges
accepted event IDs. Adaptive close requests can be persisted and sent after
the pending events for that session drain. The server finalizes an outstanding
display before close. A resumed adaptive feed opens a new session following
the exit flow. Media caching and playback URLs are independent of queue state.

Client files are src/app/(tabs)/index.tsx, src/components/feed-video.tsx,
src/services/feed.ts, src/services/interaction-tracking.ts (existing event
builder), src/services/interaction-queue.ts and src/services/interaction-uploader.ts.
Onboarding displays validated categories as soon as they arrive while waiting
for saved preferences before enabling Continue.

## Integration requirements

Use the progressive feed, interaction registration, batch and close routes
with the same authenticated user. The server defaults to balanced delivery.
Staging requires migration 010, appropriate server-only table and RLS
permissions, the pinned catalogue and checkpoint, and explicit backend
flag configuration. See ../backend/docs/adaptive_feed.md. Confirm both
adaptive and balanced responses, expired media, queued uploads and native
app termination/resume on a device before rollout.

## Validation and limitations

Under the same ESLint configuration the pre-integration HEAD mobile source
produced 19 errors and 12 warnings. Findings included render-time ref reads,
synchronous effect state changes, playback effect dependencies, JSX text and
byte-order marks. The new tooling exposed existing findings. Adaptive code
also touched the playback dependencies and exit flow. The fixes keep player
subscriptions tied to stable callbacks, use stable animation and viewability
objects, and render survey intent from state. The CommonJS test override
declares Node's __dirname. No lint rules were disabled.

Local checks passed: npm run lint, full-directory ESLint with zero warnings,
TypeScript no-emit checking, 24 mobile tests and 16 backend feed, persistence
and frozen-parity tests. Fixtures cover URL caching, preload isolation,
offline decision metadata, delayed close, retries and finalization.
These checks cover service contracts and isolated persistence. Physical-device
playback smoothness, operating-system termination during cleanup, real signed
media delivery and staging database permissions still need validation.

## Opt-in native paging

Set `EXPO_PUBLIC_ADAPTIVE_WINDOW=1` when starting Expo. Adaptive sessions
then use one native pager with committed history followed by a full-height
loading slot. Swiping onto that slot persists and flushes the frontier's
feedback before requesting its successor. Swiping backward plays history
without generating adaptive feedback. A pending successor is appended
without resetting the visible index. On an advance error, retry on the
loading slot. A stale response also offers a fresh session.

`EXPO_PUBLIC_ADAPTIVE_MEDIA_BUFFER` is a fixed capacity from 0 to 5 and
defaults to 2. The active video requests media hints separately from the authoritative
feed. The first branch assumes an immediate pass. With capacity two or
higher, the second branch assumes 80% watch plus Like. The server returns at
most two distinct URLs. A warmed URL is reused only if the authoritative
response matches its video, session, previous decision and expected state
versions. The historical signed-URL cache holds four entries. Expo owns
native media-byte cache eviction.

Development logs separate feedback acknowledgement, recommendation GET
and media readiness. Media timing on a successor reached after backward
navigation includes time until the impression is recorded, so exclude
those samples when comparing uninterrupted transitions. Browser and Node
fixtures cannot measure native swipe reliability, media bytes or first
frame timing.
