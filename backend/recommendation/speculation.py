"""Bounded, read-only prediction of media worth warming for the active item."""
from datetime import datetime, timedelta
from threading import BoundedSemaphore
from time import perf_counter

from fastapi import HTTPException
from psycopg.rows import dict_row

from backend.video_data.db_pool import get_connection
from research.recommendation.policy import Feedback
from . import exclusions, observatory
from .adaptive_feed import policy_state, resources
from .state_repository import feedback_transition

_slot = BoundedSemaphore(1)


def _snapshot(user, session, decision, window=0):
    with get_connection() as conn, conn.transaction():
        conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
        with conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute("""
                SELECT s.state, s.version AS session_version, u.version AS user_version,
                       u.ltm, d.video_id, d.display_event, d.session_version AS issued_version
                FROM public.policy_sessions s
                JOIN public.sessions raw USING (session_id)
                JOIN public.policy_users u ON u.user_id=s.user_id
                JOIN public.policy_decisions d USING (session_id)
                WHERE s.user_id=%s AND raw.user_id=%s AND s.session_id=%s AND d.decision_id=%s
                  AND s.closed_at IS NULL AND raw.ended_at IS NULL AND d.terminal_event IS NULL
                  AND s.version=d.session_version+(d.display_event IS NOT NULL)::int
                  AND (d.display_event IS NOT NULL OR u.version=d.user_version)
            """, (user, user, session, decision))
            row = cursor.fetchone()
            if row is not None and window:
                row['previous'] = exclusions.history(conn,user,session,window)
            return row


def predictions(bundle, state, ltm, video, now, capacity, *, previous=(), settings=(0, 10, True)):
    duration = bundle.catalogue.records[bundle.catalogue.id_to_row[video]].duration_seconds
    if not duration or duration <= 0:
        return []
    watched_ms = round(duration * 800)
    branches = (Feedback(video, 0., 0., False, True, False),
                Feedback(video, watched_ms/1000, min(1., watched_ms/(1000*duration)),
                         False, False, True))
    excluded = tuple(dict.fromkeys((*state['served'],video)))
    chosen = []
    for feedback in branches[:capacity]:
        terminal = now + timedelta(seconds=feedback.watch_duration)
        advanced, direction = feedback_transition(bundle.catalogue,
                                                   {**state,'served':excluded}, ltm, feedback, terminal)
        if settings[0]:
            pools, _ = exclusions.pools_for(bundle,advanced,direction,excluded,previous,settings)
            decision_state = policy_state(bundle,advanced,direction,excluded,now=terminal,pools=pools)
        else:
            decision_state = policy_state(bundle,advanced,direction,excluded,now=terminal)
        candidate = bundle.policy.recommend(decision_state)
        if candidate and candidate.video_id not in chosen:
            chosen.append(candidate.video_id)
    return chosen


def media_hints(user, session, decision, capacity, sign):
    if not _slot.acquire(blocking=False):
        raise HTTPException(429, 'Speculation busy')
    try:
        started = perf_counter()
        bundle = resources()
        settings = exclusions.configuration(bundle.retriever.config.main_k)
        row = _snapshot(user,session,decision,settings[0])
        if row is None:
            raise HTTPException(409, 'Obsolete decision')
        previous = row.get('previous', ())
        videos = predictions(bundle, row['state'], row['ltm'],row['video_id'],
                             datetime.now().astimezone(),capacity,previous=previous,settings=settings)
        hints = []
        with get_connection() as conn, conn.transaction():
            conn.execute('SET TRANSACTION READ ONLY')
            with conn.cursor(row_factory=dict_row) as cursor:
                for video in videos:
                    cursor.execute('SELECT media_uri,availability,media_sha256 FROM public.videos WHERE video_id=%s',
                                   (video,))
                    try:
                        hints.append(sign(video,cursor.fetchone()))
                    except HTTPException as error:
                        if error.status_code != 404:
                            raise
        latest = _snapshot(user,session,decision,settings[0])
        if latest != row:
            raise HTTPException(409, 'Obsolete speculation')
        hint_ms = (perf_counter()-started)*1000
        observatory.record(session,'speculation',decision=str(decision),hint_count=len(hints),
                           hint_capacity=capacity,hint_ms=hint_ms)
        return dict(session_id=str(session),decision_id=str(decision),media_preloads=hints,
                    state_versions=[row['session_version'],row['user_version']],
                    successor_versions=[row['issued_version']+2,row['user_version']+1],
                    exclusion_revision=exclusions.revision(settings,previous),
                    hint_ms=hint_ms)
    finally:
        _slot.release()
