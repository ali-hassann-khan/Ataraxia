"""Transactional Phase 8.2 state API for already authenticated, registered sessions.

Call display/finalize after InteractionRepository commits the correlated batch.
A repeated terminal request returns its original receipt. Later uploads remain
in the raw interaction/current-feedback stores and never rewrite training labels.
"""
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace
from uuid import UUID

import numpy as np
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.user_state.state import build_user_state
from backend.video_data.db_pool import get_connection
from research.recommendation.ltm import LongTermMemory
from research.recommendation.policy import Feedback
from research.recommendation.reward import RewardConfig, calculate_reward
from research.recommendation.simulator.config import SimulatorConfig
from research.recommendation.simulator.transition import update_exposure
from research.recommendation.stm import ShortTermMemory, STMConfig
from .policy import RUN1_SHA256


def fatigue(state, now):
    prior = state['prior']
    events = [{**event, 'occurred_at': datetime.fromisoformat(event['occurred_at'])}
              for event in state['events']]
    return build_user_state(events, state['watch_ms'], now,
                            previous_fatigue=prior['risk'] if prior else None,
                            elapsed_since_previous_session=now-datetime.fromisoformat(prior['end']) if prior else None)


def aggregate_feedback(catalogue, row, events, display, now, *, terminal=None, like_observable=True):
    observed = [e for e in events if display['occurred_at'] <= e['occurred_at'] <= now]
    video = row['video_id']
    item = catalogue.records[catalogue.id_to_row[video]]
    watched = sum(e['watch_duration_ms'] or 0 for e in observed if e['event_type']=='watch')
    if terminal and terminal['event_type']=='skip':
        watched = max(watched, terminal['watch_duration_ms'] or 0)
    if not item.duration_seconds or item.duration_seconds <= 0:
        raise ValueError('Missing canonical duration')
    ratio = min(1.,watched / (1000*item.duration_seconds))
    completed = bool(terminal and terminal['event_type']=='completion')
    if completed and not watched:
        raise ValueError('Completion requires watch duration')
    likes = [e['event_type']=='like' for e in observed if e['event_type'] in ('like','unlike')]
    liked = likes[-1] if likes else (False if like_observable else None)
    return Feedback(video, watched/1000, ratio, completed, ratio==0, liked)


def feedback_transition(catalogue, snapshot, direction, feedback, now):
    """Advance a displayed impression without altering the inputs or touching storage."""
    state = {**snapshot, 'events': list(snapshot['events'])}
    video, ratio = feedback.video_id, feedback.watch_ratio
    item = catalogue.records[catalogue.id_to_row[video]]
    stm = ShortTermMemory(catalogue,state['onboarding'])
    state['recent'] = (state['recent'] + [asdict(feedback)])[-STMConfig().history_window:]
    for row in state['recent']:
        short = stm.update(row['video_id'],row['watch_ratio'],liked=bool(row['liked']))
    state['stm'] = list(short.interest_vector)
    config = SimulatorConfig()
    cats = sorted(state['category'])
    current = np.array([state['category'][k] for k in cats])
    vector = np.array([float(k==item.category) for k in cats])
    state['category'] = dict(zip(cats,update_exposure(current,vector,ratio,config.repetition_retention)))
    affect = np.array([item.valence,item.arousal,*item.emotions,item.recovery_suitability])
    state['affect'] = update_exposure(np.array(state['affect']),affect,ratio,config.exposure_retention).tolist()
    marker = {'video_id':video,'occurred_at':now.isoformat()}
    ms = round(feedback.watch_duration*1000)
    if ms:
        state['events'].append({**marker,'event_type':'watch','watch_duration_ms':ms})
    if not feedback.completed:
        classification = 'early' if ratio<.25 else 'mid' if ratio<=.75 else 'late'
        state['events'].append({**marker,'event_type':'skip','metadata':{'skip_classification':classification}})
    state['watch_ms'] += ms
    state['count'] += 1
    state['last'] = now.isoformat()
    state['fatigue'] = fatigue(state,now)['fatigue_risk']
    memory = LongTermMemory(catalogue, direction)
    weight = memory.update(video, ratio, liked=bool(feedback.liked),
                           immediate_pass=feedback.immediate_pass)
    return state, list(memory.retrieval_state().interest_vector) if weight else direction


class StateRepository:
    def __init__(self, resources, connection_factory=get_connection):
        self.resources = resources
        self.catalogue = resources.catalogue
        self.connect = connection_factory

    def _owner(self, c, user, session):
        c.row_factory = dict_row
        row = c.execute('SELECT * FROM public.sessions WHERE user_id=%s AND session_id=%s FOR SHARE',
                        (user, session)).fetchone()
        if row is None:
            raise ValueError('Unknown session for user')
        return row

    def _locked(self, c, user, session):
        owner = self._owner(c, user, session)
        profile = c.execute('SELECT * FROM public.policy_users WHERE user_id=%s FOR UPDATE', (user,)).fetchone()
        active = c.execute('SELECT * FROM public.policy_sessions WHERE session_id=%s FOR UPDATE',
                           (session,)).fetchone()
        if not profile or not active or active['user_id'] != owner['user_id']:
            raise ValueError('Uninitialized policy session')
        owner['ended_at'] = active['closed_at'] or owner['ended_at']
        return owner, profile, active

    def register(self, user, session, categories):
        with self.connect() as c, c.transaction():
            owner = self._owner(c, user, session)
            # The owning session and its onboarding snapshot survive upload/registration retries.
            if c.execute('SELECT 1 FROM public.policy_sessions WHERE session_id=%s AND user_id=%s',
                         (session, user)).fetchone():
                return
            direction = self.resources.retriever.initialize_state(categories).interest_vector
            onboarding = list(map(float, direction))
            c.execute('INSERT INTO public.policy_users(user_id,ltm) VALUES (%s,%s) ON CONFLICT DO NOTHING',
                      (user, Jsonb(onboarding)))
            c.execute('SELECT user_id FROM public.policy_users WHERE user_id=%s FOR UPDATE', (user,))
            if c.execute('SELECT 1 FROM public.policy_sessions WHERE session_id=%s', (session,)).fetchone():
                return
            if owner['ended_at']:
                raise ValueError('Session closed')
            prior = c.execute('''SELECT p.state,p.closed_at AS ended_at FROM public.policy_sessions p
                WHERE p.user_id=%s AND p.closed_at<=%s
                ORDER BY p.closed_at DESC,p.session_id LIMIT 1''', (user, owner['started_at'])).fetchone()
            state = dict(categories=list(categories), onboarding=onboarding, stm=onboarding,
                         recent=[], served=[], count=0, watch_ms=0, events=[], last=None,
                         category={r.category: 0. for r in self.catalogue.records}, affect=[0.]*11,
                         prior=({'risk': fatigue(prior['state'], prior['ended_at'])['fatigue_risk'],
                                 'end': prior['ended_at'].isoformat()} if prior else None))
            state['fatigue'] = fatigue(state, owner['started_at'])['fatigue_risk']
            c.execute('INSERT INTO public.policy_sessions(session_id,user_id,state) VALUES (%s,%s,%s)',
                      (session, user, Jsonb(state)))

    def snapshot(self, user, session):
        with self.connect() as c, c.transaction():
            owner, profile, active = self._locked(c, user, session)
            now = owner['ended_at'] or c.execute('SELECT clock_timestamp() AS ts').fetchone()['ts']
            state = active['state']
            signals = fatigue(state, now)
            state.update(fatigue=signals['fatigue_risk'], recovery_need=signals['recovery_need'],
                         carryover=signals['carryover_fatigue'])
            return state, profile['ltm'], (active['version'], profile['version'])

    def recommend(self, user, session, decision, versions, action, video, features, semantic, affective):
        vector = np.asarray(features, dtype=float)
        if (vector.shape != (19,) or not np.isfinite(vector).all() or video not in self.catalogue.id_to_row
                or type(action) is not int or action not in range(4) or not 0 <= semantic <= 1
                or not 0 <= affective <= 1):
            raise ValueError('Invalid decision')
        with self.connect() as c, c.transaction():
            owner, profile, active = self._locked(c, user, session)
            existing = c.execute('SELECT * FROM public.policy_decisions WHERE decision_id=%s', (decision,)).fetchone()
            values = (UUID(str(session)), *versions, action, video, vector.tolist(), semantic, affective)
            fields = ('session_id','session_version','user_version','action','video_id','features','semantic_cost','affective_cost')
            if existing:
                if tuple(existing[k] for k in fields) != values:
                    raise ValueError('Conflicting decision retry')
                return
            if owner['ended_at'] or versions != (active['version'], profile['version']) or video in active['state']['served']:
                raise ValueError('Stale decision')
            c.execute('''INSERT INTO public.policy_decisions(decision_id,session_id,session_version,user_version,
                action,video_id,features,semantic_cost,affective_cost,policy_version)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)''',
                      (decision,*values[:5],Jsonb(values[5]),semantic,affective,RUN1_SHA256))

    def _events(self, c, session, decision):
        row = c.execute('SELECT * FROM public.policy_decisions WHERE decision_id=%s AND session_id=%s FOR UPDATE',
                        (decision,session)).fetchone()
        if not row:
            raise ValueError('Decision does not belong to session')
        events = c.execute("""SELECT * FROM public.interactions WHERE session_id=%s AND video_id=%s
            AND metadata ? 'decision_id' AND metadata->>'decision_id'=%s ORDER BY occurred_at,interaction_id""",
                           (session,row['video_id'],str(decision))).fetchall()
        return row, events

    def display(self, user, session, decision, event):
        with self.connect() as c, c.transaction():
            owner, profile, active = self._locked(c, user, session)
            row, events = self._events(c, session, decision)
            event = UUID(str(event))
            if row['display_event'] == event:
                return
            if (owner['ended_at'] or row['display_event'] or row['session_version'] != active['version']):
                raise ValueError('Stale or conflicting display')
            if not any(e['interaction_id']==event and e['event_type']=='impression'
                       and e['occurred_at']>=owner['started_at'] for e in events):
                raise ValueError('Missing matching impression')
            c.execute('UPDATE public.policy_decisions SET display_event=%s WHERE decision_id=%s',(event,decision))
            state = active['state']
            state['served'].append(row['video_id'])
            c.execute('UPDATE public.policy_sessions SET state=%s,version=version+1 WHERE session_id=%s',
                      (Jsonb(state),session))

    def finalize(self, user, session, decision, terminal_event, *, like_observable):
        if type(like_observable) is not bool:
            raise ValueError('Expected Like observability flag')
        with self.connect() as c, c.transaction():
            owner, profile, active = self._locked(c, user, session)
            row, events = self._events(c, session, decision)
            terminal_event = UUID(str(terminal_event))
            if row['terminal_event']:
                if row['terminal_event'] != terminal_event or row['like_observable'] != like_observable:
                    raise ValueError('Conflicting finalization retry')
                return row['reward']
            by_id = {e['interaction_id']: e for e in events}
            display, terminal = by_id.get(row['display_event']), by_id.get(terminal_event)
            if not display or not terminal or terminal['event_type'] not in ('skip','completion'):
                raise ValueError('Display and terminal event required')
            now = terminal['occurred_at']
            state = active['state']
            if (owner['ended_at'] or now < display['occurred_at'] or
                    (state['last'] and display['occurred_at'] < datetime.fromisoformat(state['last']))):
                raise ValueError('Closed session or out-of-order impression')
            feedback = aggregate_feedback(self.catalogue, row, events, display, now,
                                          terminal=terminal, like_observable=like_observable)
            video = row['video_id']
            costs = SimpleNamespace(video_id=video,semantic_saturation=row['semantic_cost'],
                                    affective_saturation=row['affective_cost'])
            reward = asdict(calculate_reward(feedback,costs,RewardConfig(.2,.2,.2)))
            state, direction = feedback_transition(self.catalogue, state, profile['ltm'], feedback, now)
            c.execute('UPDATE public.policy_users SET ltm=%s, version=version+1 WHERE user_id=%s',
                      (Jsonb(direction), user))
            c.execute('UPDATE public.policy_sessions SET state=%s,version=version+1 WHERE session_id=%s',
                      (Jsonb(state),session))
            c.execute('''UPDATE public.policy_decisions SET terminal_event=%s, like_observable=%s,
                finalized_at=now(), feedback=%s,reward=%s WHERE decision_id=%s''',
                      (terminal_event,like_observable,Jsonb(asdict(feedback)),Jsonb(reward),decision))
            return reward
