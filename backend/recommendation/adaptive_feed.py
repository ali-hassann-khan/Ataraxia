"""Opt-in, one-decision-at-a-time progressive feed."""
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime
import logging
import os
from uuid import uuid5
from time import perf_counter
from . import exclusions, observatory

import numpy as np
from fastapi import HTTPException

from backend.interactions.repository import InteractionRepository
from backend.video_data.db_pool import get_connection
from research.recommendation.observable_state import ObservableSession
from research.recommendation.policy import Feedback, PolicyState
from research.recommendation.reward import RewardConfig, calculate_reward, selected_costs
from types import SimpleNamespace
from .policy import worker_resources
from .state_repository import StateRepository, aggregate_feedback, fatigue, feedback_transition

STRATEGY = 'frozen_linucb_run1'
log = logging.getLogger(__name__)


def enabled():
    return os.getenv('ATARAXIA_ADAPTIVE_FEED', '').lower() in ('1', 'true')


def resources():
    return worker_resources(package=os.getenv('ATARAXIA_CATALOGUE_PACKAGE') or None,
                            checkpoint=os.getenv('ATARAXIA_POLICY_CHECKPOINT') or None)


def policy_state(bundle, snapshot, ltm, excluded, *, now=None, pools=None):
    stm = snapshot['stm']
    if pools is None:
        pools = bundle.retriever.retrieve_pools(stm, ltm, excluded)
    pools = tuple(p.candidates for p in pools.pools)
    scores = {v.video_id: v.relevance for i in (0, 2, 3) for v in pools[i]}
    query = np.asarray(stm) / np.linalg.norm(stm)
    for item in pools[1]:
        if item.video_id not in scores:
            row = bundle.catalogue.id_to_row[item.video_id]
            scores[item.video_id] = float(np.clip(bundle.catalogue.embeddings[row] @ query, -1, 1))
    recent = tuple(Feedback(**r) for r in snapshot['recent'])
    obs = ObservableSession(bundle.catalogue, horizon=30, exposure_config=bundle.exposure)
    obs.feedback = list(recent)
    obs.watch_ms = snapshot['watch_ms']
    obs.events = [{**e, 'occurred_at': datetime.fromisoformat(e['occurred_at'])} for e in snapshot['events']]
    obs.now = now if now is not None else datetime.now().astimezone()
    if snapshot['prior']:
        from research.recommendation.observable_state import SessionCarryover
        obs.previous = SessionCarryover(snapshot['prior']['risk'], datetime.fromisoformat(snapshot['prior']['end']))
    observable = replace(obs.snapshot(scores), session_progress=min(1.,snapshot['count']/30))
    return PolicyState(snapshot['count']+1,tuple(snapshot['categories']),recent,tuple(snapshot['served']),
                       tuple(stm),tuple(ltm),tuple(sorted(snapshot['category'].items())),
                       tuple(snapshot['affect']),pools,tuple(scores.items()),observable)


def next_page(user, session, after, preferences, playback, *, speculative=False):
    started = perf_counter()
    bundle = resources()
    settings = exclusions.configuration(bundle.retriever.config.main_k)
    categories = [r['name'] for r in preferences.get(user)['interests']]
    with observatory.committed(session) as telemetry, get_connection() as conn, conn.transaction():
        repo = StateRepository(bundle, lambda: nullcontext(conn))
        repo.register(user,session,categories)
        snapshot, ltm, versions = repo.snapshot(user,session)
        if conn.execute('SELECT closed_at FROM public.policy_sessions WHERE session_id=%s',
                        (session,)).fetchone()['closed_at']:
            raise HTTPException(409,'Session is closed')
        last = conn.execute('''SELECT decision_id,terminal_event FROM public.policy_decisions
            WHERE session_id=%s AND display_event IS NOT NULL ORDER BY session_version DESC LIMIT 1''',
                            (session,)).fetchone()
        if last and (not last['terminal_event'] or last['decision_id'] != after) or not last and after:
            raise HTTPException(409,'Awaiting finalized feedback or stale feed position')
        # Retries preserve the issued decision even if another session later displays a video.
        decision = uuid5(session, f'{after}:{versions}')
        existing = conn.execute('SELECT video_id FROM public.policy_decisions WHERE decision_id=%s',
                                (decision,)).fetchone()
        history_started = perf_counter()
        previous = exclusions.history(conn,user,session,settings[0])
        history_ms = (perf_counter()-history_started)*1000
        history_revision = exclusions.revision(settings,previous)
        excluded = list(snapshot['served'])
        while True:
            if existing:
                video = existing['video_id']
            else:
                retrieved = perf_counter()
                pools, diagnostics = exclusions.pools_for(bundle,snapshot,ltm,excluded,previous,settings)
                if diagnostics is not None:
                    diagnostics['history_ms'] = history_ms
                state = policy_state(bundle,snapshot,ltm,excluded,pools=pools)
                scoring = perf_counter()
                selection = bundle.policy.recommend(state)
                scored = perf_counter()
                if selection is None:
                    if diagnostics and observatory.enabled():
                        telemetry.append(('exhaustion',dict(exclusion=diagnostics)))
                    return dict(videos=[],total=0,next_cursor=None,strategy=STRATEGY)
                video = selection.video_id
            try:
                media = conn.execute('SELECT media_uri,availability,media_sha256 FROM public.videos WHERE video_id=%s',
                                    (video,)).fetchone()
                signed = playback(video, media)
            except HTTPException as exc:
                if exc.status_code != 404 or existing:
                    raise
                excluded.append(video)
                continue
            if not existing:
                costs = selected_costs(state,video)
                features = bundle.policy.features(state)
                repo.recommend(user,session,decision,versions,selection.action,video,
                               features.rows[selection.action],
                               costs.semantic_saturation,costs.affective_saturation)
            item = bundle.catalogue.records[bundle.catalogue.id_to_row[video]]
            hint = None
            if not existing and not speculative:
                alternate = next((v.video_id for group in state.pools for v in group if v.video_id != video), None)
                if alternate:
                    media = conn.execute('SELECT media_uri,availability,media_sha256 FROM public.videos WHERE video_id=%s',
                                         (alternate,)).fetchone()
                    try:
                        hint = playback(alternate, media)
                    except HTTPException:
                        pass
            if not existing and observatory.enabled():
                from research.recommendation.ablation import FEATURES, REMOVED
                telemetry.append(('recommendation', dict(decision=str(decision),video=video,title=item.title,
                    category=item.category, exclusion=diagnostics, action=selection.action,scores=selection.scores,mask=state.availability,
                    names=[f for f in FEATURES if f not in REMOVED['NoBehaviour']],
                    features=features.rows.tolist(),
                    pools=[[dict(video=v.video_id,relevance=v.relevance) for v in pool] for pool in state.pools],
                    pre=dict(fatigue=state.observables.fatigue_risk,recovery=state.observables.recovery_need,
                             progress=state.observables.session_progress, category=dict(state.category_exposure),
                             affect=state.affect_exposure,semantic=costs.semantic_saturation,
                             affective=costs.affective_saturation),
                    retrieval_ms=(scoring-retrieved)*1000,score_ms=(scored-scoring)*1000,
                    api_ms=(perf_counter()-started)*1000)))
            elif existing:
                telemetry.append(('decision_retry',dict(decision=str(decision),video=video)))
            return dict(exclusion_revision=history_revision if not existing else None,state_versions=versions,media_preload=hint,videos=[dict(video_id=video,title=item.title,category_name=item.category,
                                     decision_id=str(decision),strategy=STRATEGY)],total=1,
                        initial_playback={**signed,'decision_id':str(decision)},next_cursor=None,strategy=STRATEGY)


def state_metrics(state, ltm):
    from research.recommendation.stm import unit
    return dict(fatigue=state['fatigue'], recovery=state.get('recovery_need'),
                progress=min(1,state['count']/30), category=state['category'], affect=state['affect'],
                stm_drift=float(1-np.dot(unit(state['stm']),unit(state['onboarding']))),
                ltm_drift=float(1-np.dot(unit(ltm),unit(state['onboarding']))))


def consume(repo,user,session,decision,telemetry, received=()):
    with repo.connect() as conn, conn.transaction():
        owner, profile, active = repo._locked(conn,user,session)
        row, events = repo._events(conn,session,decision)
        if owner['ended_at'] or (not row['display_event'] and row['session_version'] != active['version']):
            log.info('Late or superseded decision feedback retained in raw history: %s', decision)
            return
        if row['terminal_event']:
            return
        display = next((e for e in events if e['event_type']=='impression' and
                        (row['display_event'] is None or row['display_event']==e['interaction_id'])),None)
        if not display:
            return
        repo.display(user,session,decision,display['interaction_id'])
        if not row['display_event']:
            telemetry.append((session,'display',dict(decision=str(decision),video=row['video_id'])))
        terminal = next((e for e in events if e['event_type'] in ('completion','skip')
                         and e['occurred_at']>=display['occurred_at']),None)
        if terminal:
            # Completion can arrive before its watch chunk in an offline batch.
            if terminal['event_type']=='completion' and not any(
                    e['event_type']=='watch' and e['watch_duration_ms'] and
                    display['occurred_at']<=e['occurred_at']<=terminal['occurred_at'] for e in events):
                return
            finish(repo,conn,user,session,decision,terminal['interaction_id'],telemetry)
        elif observatory.enabled():
            live = [e for e in events if e['interaction_id'] in received
                    and e['occurred_at'] >= display['occurred_at']]
            if not live:
                return
            telemetry.append((session,'provisional', dict(
                build=lambda: provisional_feedback(repo.catalogue, active['state'], profile['ltm'],
                                                   row, events, display, live))))


def provisional_feedback(catalogue, state, direction, row, events, display, live):
    now = max(e['occurred_at'] for e in events)
    feedback = aggregate_feedback(catalogue,row,events,display,now)
    predicted, ltm = feedback_transition(catalogue,state,direction,feedback,now)
    predicted.update(fatigue(predicted,now))
    metrics = state_metrics(predicted,ltm)
    metrics.update(semantic=row['semantic_cost'],affective=row['affective_cost'])
    costs = SimpleNamespace(video_id=row['video_id'],semantic_saturation=row['semantic_cost'],
                            affective_saturation=row['affective_cost'])
    reward = calculate_reward(feedback,costs,RewardConfig(.2,.2,.2))
    return dict(decision=str(row['decision_id']),video=row['video_id'],feedback=asdict(feedback),
                provisional=metrics,provisional_reward=asdict(reward),
                interactions=[e['event_type'] for e in live])


def finish(repo,conn,user,session,decision,event,telemetry):
    reward = repo.finalize(user,session,decision,event,like_observable=True)
    if observatory.enabled():
        row = conn.execute('SELECT feedback, video_id FROM public.policy_decisions WHERE decision_id=%s',(decision,)).fetchone()
        state, ltm, _ = repo.snapshot(user,session)
        from research.recommendation.stm import unit
        telemetry.append((session,'feedback',dict(decision=str(decision),video=row['video_id'],
            feedback=row['feedback'],reward=reward,post=dict(
                fatigue=state['fatigue'],recovery=state['recovery_need'],progress=min(1,state['count']/30),
                category=state['category'],affect=state['affect'],
                stm_drift=float(1-np.dot(unit(state['stm']),unit(state['onboarding']))),
                ltm_drift=float(1-np.dot(unit(ltm),unit(state['onboarding'])))))))


def ingest(repository,user,events):
    telemetry = []

    with repository.connection_factory() as conn, conn.transaction():
        local = lambda: nullcontext(conn)
        repo = StateRepository(resources(),local)
        # Serialize against close before writing the raw batch.
        for session in sorted({e.session_id for e in events if e.metadata.get('decision_id')}):
            repo._locked(conn,user,session)
        received = {e.event_id for e in events if e.metadata.get('decision_id')}
        if received and observatory.enabled():
            received.difference_update(row['interaction_id'] for row in conn.execute(
                'SELECT interaction_id FROM public.interactions WHERE interaction_id=ANY(%s::uuid[])',
                (list(received),)))
        result = InteractionRepository(local).insert_batch(user,events)
        for session, decision in dict.fromkeys((e.session_id,e.metadata['decision_id']) for e in events
                                               if e.metadata.get('decision_id')):
            consume(repo,user,session,decision,telemetry,received)
    for sid,kind,payload in telemetry:
        try:
            if kind == 'provisional':
                payload = payload['build']()
            observatory.record(sid,kind,**payload)
        except Exception:
            log.exception('Observatory event could not be published')
    return result


def close(repository,user,session):
    telemetry = []
    with repository.connection_factory() as conn, conn.transaction():
        local = lambda: nullcontext(conn)
        raw = InteractionRepository(local)
        from psycopg.rows import dict_row
        conn.row_factory = dict_row
        conn.execute('SELECT session_id FROM public.sessions WHERE user_id=%s AND session_id=%s FOR UPDATE',
                     (user,session))
        pending = conn.execute('''SELECT d.* FROM public.policy_decisions d JOIN public.policy_sessions s
            USING(session_id) WHERE s.user_id=%s AND session_id=%s AND display_event IS NOT NULL
            AND terminal_event IS NULL''',(user,session)).fetchone()
        if pending:
            repo = StateRepository(resources(),local)
            did = pending['decision_id']
            eid = uuid5(did,'session-close')
            conn.execute('''INSERT INTO public.interactions(interaction_id,session_id,video_id,event_type,
                occurred_at,metadata) SELECT %s,%s,%s,'skip',greatest(clock_timestamp(),max(occurred_at)),
                jsonb_build_object('decision_id',%s::text) FROM public.interactions
                WHERE session_id=%s AND metadata->>'decision_id'=%s ON CONFLICT DO NOTHING''',
                         (eid,session,pending['video_id'],str(did),session,str(did)))
            finish(repo,conn,user,session,did,eid,telemetry)
        result = raw.close_session(session,user)
    for sid,kind,payload in telemetry:
        observatory.record(sid,kind,**payload)
    return result
