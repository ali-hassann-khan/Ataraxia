# Ataraxia Recommendation Observatory

A standalone React, TypeScript and Vite dashboard. The local FastAPI worker
streams bounded decision, provisional feedback, and finalized state telemetry over localhost-only SSE. The browser reconnects using its last event cursor. The backend proxies previews without disclosing signed S3 URLs.

## Local demonstration

Prepare the isolated Supabase CLI stack and local catalogue first using
`bash scripts/prepare_manual_adaptive_db.sh` after starting the dedicated local
stack at `~/.local/share/ataraxia-manual`. In three terminals from the repo root:

```bash
export ATARAXIA_OBSERVATORY=1
.venv/bin/python -B scripts/manual_adaptive_backend.py --lan
```

```bash
cd mobile
export EXPO_PUBLIC_API_URL="http://$(ipconfig getifaddr en0):8000"
./node_modules/.bin/expo start --lan --clear
```

```bash
cd observatory
npm ci
npm run dev
```

Open http://127.0.0.1:5173 and select an anonymized profile. Use a
local test account on mobile. This setup uses local auth and PostgreSQL.
Preview bytes are read from the configured S3 media through the backend.

## Metrics and scope

Select a session and inspect its recorded decisions, pools, masked scores and
19-column action inputs. The feed and timeline distinguish recommendations,
confirmed displays, finalized feedback, decision retries and operational
fallbacks. Feedback includes watch duration and ratio, completion and Like.
The post-feedback view includes progress, fatigue, recovery, category and
affect exposure, and cosine drift from onboarding for STM and LTM.
Session charts include engagement, weighted penalties, scalar reward and
state evolution. Timing measures the adaptive handler, policy-state construction
including retrieval, and scoring. It excludes network transit.

Telemetry is disabled by default and scoped to a single local backend worker.
History is the last 1,024 captured events across sessions in that worker.
Restarting the worker clears telemetry. Persisted sessions provide selected features, video IDs, display and feedback records. Earlier sessions lack full pool and per-arm telemetry. Profiles refresh every four seconds. Open sessions count as active for 45 seconds after activity or an authenticated mobile heartbeat. Heartbeats are process-local and sent every 15 seconds while the feed is foregrounded.
Mobile timing follows committed uploads, including offline batches.


Live watch samples are sent about once per second during adaptive playback.
Likes and unlikes use the durable interaction queue and appear before
finalization. The provisional panel projects the outcome if the current
impression ended now. Each projection starts from the committed state.
The projected reward and memory are display-only. The normal terminal event
still finalizes and persists the impression once.

If port 8000 is busy, launch the local backend with `--port 18086` and run
`ATARAXIA_OBSERVATORY_BACKEND=http://127.0.0.1:18086 npm run dev -- --port 5174`
from the Observatory directory. Use the backend's chosen port in Expo too.
