"""Bounded, process-local telemetry for the opt-in local developer dashboard."""
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from ipaddress import ip_address
from uuid import UUID
from urllib.parse import urlsplit
from psycopg.rows import dict_row
from backend.video_data.db_pool import get_connection
import json
import os
from threading import Condition

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

events = deque(maxlen=1024)
ready = Condition()
sequence = 0
heartbeats = {}


def heartbeat(user, session):
    if not enabled():
        return
    with get_connection() as conn, conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        owned = conn.execute('SELECT 1 FROM public.sessions WHERE session_id=%s AND user_id=%s AND ended_at IS NULL',
                             (session,user)).fetchone()
    if owned:
        with ready:
            now = datetime.now(timezone.utc)
            for sid in list(heartbeats):
                if (now-heartbeats[sid]).total_seconds()>=45:
                    del heartbeats[sid]
            heartbeats[session] = now


def playback_status(user, session, decision, event):
    if not enabled():
        return
    with get_connection() as conn, conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        row = conn.execute("""
            SELECT d.video_id FROM public.policy_decisions d
            JOIN public.sessions s USING (session_id)
            WHERE s.user_id=%s AND s.session_id=%s AND d.decision_id=%s AND s.ended_at IS NULL
        """, (user,session,decision)).fetchone()
    if row is not None:
        record(session,event,decision=str(decision),video=row["video_id"] if isinstance(row,dict) else row[0])


def enabled():
    return os.getenv('ATARAXIA_OBSERVATORY') == '1'


def record(session, kind, **details):
    if not enabled():
        return
    global sequence
    with ready:
        sequence += 1
        events.append(dict(id=sequence, session=str(session), kind=kind,
                           time=datetime.now(timezone.utc).isoformat(), **details))
        ready.notify_all()


@contextmanager
def committed(session):
    pending = []
    yield pending
    for kind, payload in pending:
        record(session, kind, **payload)


def router(playback=None):
    api = APIRouter(prefix='/observatory')

    def authorize(request):
        if not enabled():
            raise HTTPException(404)
        try:
            local = request.client and ip_address(request.client.host).is_loopback
        except ValueError:
            local = False
        host = request.url.hostname
        origin = request.headers.get('origin')
        if (not local or host not in ('127.0.0.1', 'localhost', '::1')
                or (origin and urlsplit(origin).hostname not in ('127.0.0.1', 'localhost', '::1'))
                or any(request.headers.get(h) for h in ('forwarded','x-forwarded-for'))):
            raise HTTPException(403)

    @api.get('/profiles')
    def profiles(request: Request):
        authorize(request)
        with get_connection() as conn, conn.transaction():
            conn.row_factory = dict_row
            conn.execute('SET TRANSACTION READ ONLY')
            rows = conn.execute("""SELECT u.id, s.session_id, s.started_at, s.ended_at,
                greatest(u.created_at,s.started_at,s.ended_at,i.last_seen) AS last_active
                FROM auth.users u LEFT JOIN public.sessions s ON s.user_id=u.id
                LEFT JOIN LATERAL (SELECT max(received_at) AS last_seen FROM public.interactions
                    WHERE session_id=s.session_id) i ON true
                ORDER BY last_active DESC NULLS LAST""").fetchall()
        now = datetime.now(timezone.utc)
        result = {}
        with ready:
            pulses = heartbeats.copy()
        for row in rows:
            alias = 'Profile ' + sha256(row['id'].bytes).hexdigest()[:12]
            profile = result.setdefault(alias, dict(name=alias,last_active=None,online=False,sessions=[]))
            sid = row['session_id']
            last = max((x for x in (row['last_active'],pulses.get(sid)) if x is not None), default=None)
            if last and (not profile['last_active'] or last>profile['last_active']):
                profile['last_active'] = last
            if sid:
                active = not row['ended_at'] and last is not None and (now-last).total_seconds()<45
                profile['online'] |= active
                profile['sessions'].append(dict(id=sid,state='Active' if active else ('Closed' if row['ended_at'] else 'Inactive'),last_active=last))
        return list(result.values())

    @api.get('/history/{session}')
    def history(session: UUID, request: Request):
        authorize(request)
        from research.recommendation.ablation import FEATURES, REMOVED
        with get_connection() as conn, conn.transaction():
            conn.row_factory = dict_row
            conn.execute('SET TRANSACTION READ ONLY')
            rows = conn.execute("""SELECT d.decision_id,d.action,d.video_id,d.features,d.recommended_at,
                d.feedback,d.reward,d.finalized_at,i.occurred_at AS displayed_at
                FROM public.policy_decisions d LEFT JOIN public.interactions i ON i.interaction_id=d.display_event
                WHERE d.session_id=%s ORDER BY d.recommended_at""",(session,)).fetchall()
        result = []
        for row in rows:
            base = dict(session=str(session), decision=str(row['decision_id']), video=row['video_id'])
            features = [None]*4
            features[row['action']] = row['features']
            result.append(dict(base,kind='recommendation',time=row['recommended_at'],action=row['action'],
                               names=[n for n in FEATURES if n not in REMOVED['NoBehaviour']],features=features))
            if row['displayed_at']:
                result.append(dict(base,kind='display',time=row['displayed_at']))
            if row['finalized_at']:
                result.append(dict(base,kind='feedback',time=row['finalized_at'],
                                   feedback=row['feedback'],reward=row['reward']))
        return [dict(row,id=-index-1) for index,row in enumerate(result)]

    @api.get('/preview/{video}')
    def preview(video: str, request: Request):
        authorize(request)
        if not playback:
            raise HTTPException(404)
        from urllib.request import urlopen, Request as MediaRequest
        from urllib.error import HTTPError
        headers = {'Range': request.headers['range']} if 'range' in request.headers else {}
        try:
            upstream = urlopen(MediaRequest(playback(video)['playback_url'], headers=headers), timeout=10)
        except HTTPError as error:
            error.close()
            raise HTTPException(502, 'Preview unavailable') from None
        except OSError:
            raise HTTPException(502, 'Preview unavailable') from None

        def body():
            with upstream:
                while chunk := upstream.read(65536):
                    yield chunk
        return StreamingResponse(body(), status_code=upstream.status, media_type='video/mp4',
                                 headers={'Cache-Control': 'no-store'})

    @api.get('/events')
    def stream(request: Request, after: int = 0):
        authorize(request)

        def generate():
            with ready:
                cursor = after if after <= sequence else 0
            if cursor != after:
                yield 'data: {"kind":"reset"}\n\n'
            while True:
                with ready:
                    ready.wait_for(lambda: sequence > cursor, timeout=3)
                    rows = [row for row in events if row['id'] > cursor]
                if not rows:
                    yield ': heartbeat\n\n'
                for row in rows:
                    cursor = row['id']
                    yield 'data: ' + json.dumps(row, allow_nan=False) + '\n\n'

        return StreamingResponse(generate(), media_type='text/event-stream',
                                 headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})

    return api


def list_events():
    with ready:
        return list(events)
