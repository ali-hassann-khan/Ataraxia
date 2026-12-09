"""User-level cooldown eligibility, independent of policy-facing history."""
from collections import Counter
from hashlib import sha256
from psycopg.rows import dict_row
import json
import os


def configuration(pool_size):
    if os.getenv('ATARAXIA_SESSION_EXCLUSION', '').lower() not in ('1', 'true'):
        return 0, pool_size, True
    window = int(os.getenv('ATARAXIA_EXCLUSION_SESSIONS', '10'))
    target = int(os.getenv('ATARAXIA_EXCLUSION_MIN_RELEVANT', str(pool_size)))
    if not 1 <= window <= 100 or not 1 <= target <= pool_size:
        raise ValueError('Invalid session exclusion window or relevance target')
    return window, target, os.getenv('ATARAXIA_EXCLUSION_RELAX', '1').lower() in ('1', 'true')


HISTORY_SQL = """
WITH previous AS (
    SELECT p.session_id, s.started_at
    FROM public.policy_sessions p
    JOIN public.sessions s USING (session_id)
    JOIN public.sessions current_session ON current_session.session_id=%s
    WHERE p.user_id=%s
      AND (s.started_at,s.session_id)<(current_session.started_at,current_session.session_id)
      AND EXISTS (
          SELECT 1 FROM public.policy_decisions d
          WHERE d.session_id=p.session_id AND d.display_event IS NOT NULL
      )
    ORDER BY s.started_at DESC, p.session_id DESC
    LIMIT %s
)
SELECT ARRAY(
    SELECT d.video_id FROM public.policy_decisions d
    WHERE d.session_id=p.session_id AND d.display_event IS NOT NULL
    ORDER BY d.video_id
) AS videos
FROM previous p ORDER BY p.started_at DESC, p.session_id DESC
"""


def history(conn, user, session, window):
    if not window:
        return ()
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(HISTORY_SQL, (session, user, window))
        return tuple(tuple(row['videos']) for row in cursor)


def revision(settings, previous):
    return sha256(json.dumps((settings,previous), separators=(',',':')).encode()).hexdigest() if settings[0] else None


def pools_for(bundle, snapshot, ltm, current, previous, settings):
    retriever = bundle.retriever
    window, target, relax = settings
    if not window:
        return retriever.retrieve_pools(snapshot['stm'], ltm, current), None
    # Probe only the two relevance pools. Recovery and diversity have their own gates.
    ranked = retriever.prepare_rankings(snapshot['stm'],ltm)
    pinned = set(current)
    valid = bundle.catalogue.id_to_row
    counts = Counter(video for group in previous for video in group if video in valid and video not in pinned)
    excluded = pinned | counts.keys()
    effective = len(previous)
    if relax:
        for group in reversed(previous):
            if retriever.sufficient(ranked,excluded,target):
                break
            for video in group:
                if video in counts:
                    counts[video] -= 1
                    if not counts[video]:
                        excluded.remove(video)
            effective -= 1
    pools = retriever.retrieve_pools(snapshot['stm'],ltm,excluded,rankings=ranked)
    remaining = len(valid) - len(excluded)
    reason = None
    if not any(pools.availability_mask):
        reason = 'no_relevant_candidates' if remaining else 'catalogue_exhausted'
    elif effective < len(previous):
        reason = 'insufficient_relevant_candidates'
    return pools, dict(configured_window=window, effective_window=effective,
                       excluded_videos=len(excluded), remaining_eligible=remaining, reason=reason)
