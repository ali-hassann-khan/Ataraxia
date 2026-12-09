"""Start a disposable Unix-socket-only PostgreSQL cluster; never use an ambient DSN."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

from backend.recommendation.state_repository import StateRepository
from research.recommendation.four_pools import FourPoolRetriever
from research.recommendation.tests.test_simulator import catalogue


class PersistenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cluster = Path(tmp.name)/'db'
        subprocess.run(['initdb','-D',cluster,'-U','fixture','-A','trust','--no-locale','-E','UTF8'],check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run(['pg_ctl','-D',cluster,'-l',str(cluster.parent/'log'),'-o',
                        f"-k '{tmp.name}' -c listen_addresses='' -c fsync=off",'-w','start'],check=True,
                       stdout=subprocess.DEVNULL)
        cls.addClassCleanup(subprocess.run,['pg_ctl','-D',cluster,'-m','fast','-w','stop'],
                            stdout=subprocess.DEVNULL,check=True)
        cls.connect = staticmethod(lambda: psycopg.connect(host=tmp.name,hostaddr='',port=5432,
                                                           dbname='postgres',user='fixture'))
        with cls.connect() as c:
            c.execute('''CREATE SCHEMA auth; CREATE TABLE auth.users(id uuid primary key);
                CREATE TABLE videos(video_id text primary key);
                INSERT INTO videos VALUES ('A'),('B');
                CREATE TABLE sessions(session_id uuid primary key,user_id uuid,started_at timestamptz DEFAULT now(),ended_at timestamptz);
                CREATE TABLE interactions(interaction_id uuid primary key,session_id uuid,video_id text,event_type text,
                    occurred_at timestamptz,watch_duration_ms bigint,metadata jsonb);''')
            c.commit()
            c.execute((Path(__file__).resolve().parents[1]/'migrations/010_recommendation_state.sql').read_text())

    def setUp(self):
        self.user, self.sid = uuid4(), uuid4()
        self.resources = SimpleNamespace(catalogue=catalogue())
        self.resources.retriever = FourPoolRetriever(self.resources.catalogue)
        self.repo = StateRepository(self.resources,self.connect)
        with self.connect() as c:
            c.execute('INSERT INTO auth.users VALUES (%s)',(self.user,))
        self.new_session(self.sid)

    def new_session(self,sid):
        with self.connect() as c:
            c.execute('INSERT INTO sessions(session_id,user_id) VALUES (%s,%s)',(sid,self.user))
        self.repo.register(self.user,sid,['Other'])

    def event(self,session,decision,kind,ms=None):
        eid=uuid4()
        with self.connect() as c:
            c.execute("INSERT INTO interactions(interaction_id,session_id,video_id,event_type,occurred_at,watch_duration_ms,metadata) VALUES (%s,%s,'A',%s,clock_timestamp(),%s,%s)",
                      (eid,session,kind,ms,Jsonb({'decision_id':str(decision)})))
        return eid

    def prepare(self,sid):
        d=uuid4()
        _,_,v=self.repo.snapshot(self.user,sid)
        args=(self.user,sid,d,v,0,'A',[0.]*19,.1,.2)
        self.repo.recommend(*args)
        self.repo.recommend(*args)
        self.assertEqual(self.repo.snapshot(self.user,sid)[0]['served'],[])
        e=self.event(sid,d,'impression')
        self.repo.display(self.user,sid,d,e)
        self.repo.display(self.user,sid,d,e)
        self.event(sid,d,'watch',3000)
        self.event(sid,d,'like')
        terminal=self.event(sid,d,'skip',3000)
        return d,terminal

    def test_meaningful_display_history_and_expiry(self):
        from backend.recommendation import exclusions

        for index in range(12):
            session = uuid4()
            self.new_session(session)
            self.repo.register(self.user, session, [])
            _, _, versions = self.repo.snapshot(self.user, session)
            decision = uuid4()
            video = 'B' if index < 2 else 'A'
            self.repo.recommend(self.user, session, decision, versions, 0, video, [0.]*19, 0., 0.)
            if index == 11:
                continue  # Ledger issuance alone is not a meaningful session.
            with self.connect() as connection:
                event = uuid4()
                connection.execute(
                    "INSERT INTO interactions(interaction_id,session_id,video_id,event_type,occurred_at,metadata)"
                    " VALUES (%s,%s,%s,'impression',now(),%s)",
                    (event,session,video,Jsonb({'decision_id':str(decision)})))
            self.repo.display(self.user, session, decision, event)
        current = uuid4()
        self.new_session(current)
        with self.connect() as connection:
            self.assertEqual(exclusions.history(connection,self.user,current,10), (('A',),)*9+(('B',),))
            self.assertEqual(exclusions.history(connection,self.user,current,9), (('A',),)*9)
            self.assertEqual(exclusions.history(connection,self.user,self.sid,10), ())
            self.assertEqual(exclusions.history(connection,uuid4(),current,10), ())

    def test_replay_restart_carryover_and_late_unlike(self):
        d,t=self.prepare(self.sid)
        finish=lambda _: self.repo.finalize(self.user,self.sid,d,t,like_observable=True)
        with ThreadPoolExecutor(2) as pool:
            a,b=pool.map(finish,range(2))
        self.assertEqual(a,b)
        self.assertAlmostEqual(a['scalar_reward'],.8*.25+.2-.2*.1-.2*.2)
        self.event(self.sid,d,'unlike')
        self.assertEqual(finish(0),a)
        repo=StateRepository(self.resources,self.connect)
        state,ltm,versions=repo.snapshot(self.user,self.sid)
        self.assertEqual((state['count'],state['watch_ms'],state['served'],versions),(1,3000,['A'],(2,1)))
        self.assertNotEqual(ltm,state['onboarding'])
        self.assertAlmostEqual(state['category'][self.resources.catalogue.records[0].category],.05)
        with self.connect() as c:
            c.execute('UPDATE sessions SET ended_at=now() WHERE session_id=%s',(self.sid,))
            c.execute('UPDATE sessions SET ended_at=NULL WHERE session_id=%s',(self.sid,))
        repo.register(self.user,self.sid,[])  # No fresh onboarding input is needed on a retry.
        with self.assertRaises(ValueError):
            repo.recommend(self.user,self.sid,uuid4(),versions,1,'B',[0.]*19,.1,.2)
        sid=uuid4()
        self.new_session(sid)
        fresh,new_ltm,_=repo.snapshot(self.user,sid)
        self.assertEqual(new_ltm,ltm)
        self.assertEqual((fresh['stm'],fresh['count']),(fresh['onboarding'],0))
        self.assertGreater(fresh['fatigue'],0)

    def test_concurrent_sessions_and_transaction_rollback(self):
        sid=uuid4()
        self.new_session(sid)
        jobs=[(s,*self.prepare(s)) for s in (self.sid,sid)]
        with self.assertRaises(ValueError):
            self.repo.finalize(self.user,*jobs[0][:2],uuid4(),like_observable=True)
        self.assertEqual(self.repo.snapshot(self.user,self.sid)[0]['count'],0)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda args:self.repo.finalize(self.user,*args,like_observable=True),jobs))
        for s in (self.sid,sid):
            state,_,versions=self.repo.snapshot(self.user,s)
            self.assertEqual((state['count'],versions),(1,(2,2)))

    def test_like_reversal_before_terminal_and_atomic_failure(self):
        sid=self.sid
        d=uuid4()
        args=(self.user,sid,d,(0,0),0,'A',[0.]*19,.1,.2)
        self.repo.recommend(*args)
        self.repo.display(self.user,sid,d,self.event(sid,d,'impression'))
        self.event(sid,d,'like')
        self.event(sid,d,'unlike')
        t=self.event(sid,d,'skip',3000)
        before=self.repo.snapshot(self.user,sid)
        # Fail the last write after both memory updates, then retry successfully.
        with self.connect() as c:
            c.execute('ALTER TABLE policy_decisions ADD CONSTRAINT fail_receipt CHECK (terminal_event IS NULL) NOT VALID')
        try:
            with self.assertRaises(psycopg.errors.CheckViolation):
                self.repo.finalize(self.user,sid,d,t,like_observable=True)
            self.assertEqual(self.repo.snapshot(self.user,sid),before)
        finally:
            with self.connect() as c:
                c.execute('ALTER TABLE policy_decisions DROP CONSTRAINT fail_receipt')
        result=self.repo.finalize(self.user,sid,d,t,like_observable=True)
        self.assertAlmostEqual(result['engagement_reward'],.2)
        self.assertEqual(self.repo.snapshot(self.user,sid)[1],before[1])

    def test_adaptive_delivery_retry_ingest_and_close(self):
        from datetime import datetime, timezone
        from unittest.mock import patch
        from backend.recommendation import adaptive_feed as feed
        from backend.recommendation.policy import FrozenPolicy, ROOT, FREEZE
        from research.recommendation.exposure import ExposureConfig
        from backend.interactions.models import InteractionEventRequest
        from backend.interactions.repository import InteractionRepository
        from fastapi import HTTPException
        import json

        freeze = json.loads(FREEZE.read_text())
        self.resources.policy = FrozenPolicy(freeze, ROOT / freeze['checkpoints']['NoBehaviour']['1']['path'])
        self.resources.exposure = ExposureConfig(**freeze['exposures']['hybrid'])
        prefs = SimpleNamespace(get=lambda _: {'interests':[{'name':'Other'}]})
        raw = InteractionRepository(self.connect)
        with self.connect() as c:
            c.execute('ALTER TABLE videos ADD COLUMN IF NOT EXISTS media_uri text, ADD COLUMN IF NOT EXISTS availability text, ADD COLUMN IF NOT EXISTS media_sha256 text')
        with patch.object(feed,'get_connection',self.connect), patch.object(feed,'resources',return_value=self.resources):
            def page(after=None):
                return feed.next_page(self.user,self.sid,after,prefs,lambda vid,_:{'video_id':vid})
            with ThreadPoolExecutor(2) as pool:
                first, retry = [result['videos'][0] for result in pool.map(lambda _: page(), range(2))]
            self.assertEqual(first,retry)
            state, ltm, versions = self.repo.snapshot(self.user,self.sid)
            self.assertEqual((state['served'],state['count'],versions),([] ,0,(0,0)))
            with self.connect() as c:
                self.assertEqual(c.execute('SELECT count(*) FROM policy_decisions WHERE session_id=%s',
                                           (self.sid,)).fetchone()[0],1)
                # Simulate a concurrent session changing the shared policy version
                # before the client receives its authoritative response.
                c.execute('UPDATE policy_users SET version=version+1 WHERE user_id=%s',(self.user,))
            new = page()['videos'][0]
            self.assertNotEqual(new['decision_id'],first['decision_id'])
            self.assertEqual(new['video_id'],first['video_id'])
            self.assertEqual(self.repo.snapshot(self.user,self.sid)[1],ltm)
            first = new
            from backend.recommendation import speculation
            from uuid import UUID
            before = self.repo.snapshot(self.user,self.sid)
            with patch.object(speculation,'get_connection',self.connect), patch.object(
                speculation,'resources',return_value=self.resources
            ):
                with self.assertRaises(HTTPException) as stale:
                    speculation.media_hints(self.user,self.sid,UUID(retry['decision_id']),2,lambda vid,_:{'video_id':vid})
                self.assertEqual(stale.exception.status_code,409)
                hints = speculation.media_hints(self.user,self.sid,UUID(new['decision_id']),2,lambda vid,_:{'video_id':vid})
                self.assertEqual(hints['successor_versions'],[2,2])
                self.assertEqual(len(hints['media_preloads']),1)  # Only one eligible successor in fixture.
                # Exercise the two feedback branches independently of the tiny catalogue.
                with patch.object(speculation,'policy_state', side_effect=lambda _bundle, advanced, *_args, **_kwargs:
                                  advanced['recent'][-1]['liked']):
                    synthetic_policy = SimpleNamespace(recommend=lambda liked:
                        SimpleNamespace(video_id='high' if liked else 'low'))
                    branches = SimpleNamespace(catalogue=self.resources.catalogue,policy=synthetic_policy)
                    self.assertEqual(speculation.predictions(
                        branches,state,ltm,new['video_id'],datetime.now(timezone.utc),2), ['low','high'])
                with patch.dict('os.environ', {'ATARAXIA_SESSION_EXCLUSION':'1'}):
                    with patch.object(feed.exclusions,'pools_for',wraps=feed.exclusions.pools_for) as eligible:
                        enabled_hints = speculation.media_hints(
                            self.user,self.sid,UUID(new['decision_id']),2,lambda vid,_:{'video_id':vid})
                    self.assertEqual(eligible.call_count,2)
                    self.assertEqual(enabled_hints['media_preloads'],hints['media_preloads'])
                    self.assertIsNotNone(enabled_hints['exclusion_revision'])
                self.assertEqual(before,self.repo.snapshot(self.user,self.sid))
                self.assertTrue(speculation._slot.acquire(blocking=False))
                try:
                    with self.assertRaises(HTTPException) as busy:
                        speculation.media_hints(self.user,self.sid,UUID(new['decision_id']),2,lambda vid,_:{})
                    self.assertEqual(busy.exception.status_code,429)
                finally:
                    speculation._slot.release()
            with self.connect() as c:
                self.assertEqual(c.execute('SELECT count(*) FROM policy_decisions WHERE session_id=%s',
                                           (self.sid,)).fetchone()[0],2)
                self.assertEqual(c.execute('SELECT count(*) FROM interactions WHERE session_id=%s',
                                           (self.sid,)).fetchone()[0],0)
            def event(item, kind):
                return InteractionEventRequest(event_id=uuid4(), session_id=self.sid, video_id=item['video_id'],
                    event_type=kind,occurred_at=datetime.now(timezone.utc),metadata={'decision_id':item['decision_id']})
            show=event(first,'impression')
            feed.ingest(raw,self.user,[show])
            with self.assertRaises(HTTPException):
                page()
            from backend.recommendation import observatory
            with self.connect() as conn:
                conn.execute('ALTER TABLE interactions ADD COLUMN IF NOT EXISTS received_at timestamptz DEFAULT now()')
                conn.execute("""CREATE TABLE IF NOT EXISTS user_video_feedback (
                    user_id uuid, video_id text, is_liked boolean, updated_at timestamptz DEFAULT now(),
                    PRIMARY KEY(user_id,video_id))""")
            _, committed_ltm, committed_versions = self.repo.snapshot(self.user,self.sid)
            watch = event(first,'watch').model_copy(update={'watch_duration_ms':1000})
            next_watch = event(first,'watch').model_copy(update={'watch_duration_ms':750})
            like = event(first,'like')
            unlike = event(first,'unlike')
            with patch.dict('os.environ',{'ATARAXIA_OBSERVATORY':'1'}), patch.object(observatory,'get_connection',self.connect):
                for status in ('play','pause','resume'):
                    observatory.playback_status(self.user,self.sid,UUID(first['decision_id']),status)
                observatory.playback_status(uuid4(),self.sid,UUID(first['decision_id']),'pause')
            playback = [e['kind'] for e in observatory.events if e['session']==str(self.sid)
                        and e['kind'] in ('play','pause','resume')]
            self.assertEqual(playback,['play','pause','resume'])
            with patch.dict('os.environ',{'ATARAXIA_OBSERVATORY':'1'}):
                feed.ingest(raw,self.user,[watch])
                feed.ingest(raw,self.user,[next_watch])
                feed.ingest(raw,self.user,[like])
                feed.ingest(raw,self.user,[unlike])
                feed.ingest(raw,self.user,[unlike])
            frames = [e for e in observatory.events if e['session']==str(self.sid)
                      and e['kind']=='provisional']
            self.assertEqual([e['interactions'] for e in frames],[['watch'],['watch'],['like'],['unlike']])
            self.assertEqual([e['feedback']['liked'] for e in frames],[False,False,True,False])
            self.assertEqual([e['feedback']['watch_duration'] for e in frames],[1.,1.75,1.75,1.75])
            import asyncio
            import json
            from starlette.requests import Request

            async def read_stream():
                endpoint = next(route.endpoint for route in observatory.router().routes
                                if route.path == '/observatory/events')
                request = Request(dict(type='http',scheme='http',path='/observatory/events',
                    headers=[(b'host',b'localhost')],client=('127.0.0.1',1234)))
                response = endpoint(request,after=frames[-2]['id'])
                async for chunk in response.body_iterator:
                    return json.loads(chunk.removeprefix('data: '))
            with patch.dict('os.environ',{'ATARAXIA_OBSERVATORY':'1'}):
                self.assertEqual(asyncio.run(read_stream()),frames[-1])
            state, ltm, versions = self.repo.snapshot(self.user,self.sid)
            self.assertEqual((state['count'],ltm,versions),(0,committed_ltm,committed_versions))
            skip=event(first,'skip')
            feed.ingest(raw,self.user,[skip])
            feed.ingest(raw,self.user,[skip])
            from uuid import UUID
            second=page(UUID(first['decision_id']))['videos'][0]
            self.assertNotEqual(first['video_id'],second['video_id'])
            feed.ingest(raw,self.user,[event(second,'impression')])
            feed.close(raw,self.user,self.sid)
            self.assertEqual(self.repo.snapshot(self.user,self.sid)[0]['count'],2)

    def test_observatory_directory_and_persisted_history(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from backend.recommendation import observatory

        decision, terminal = self.prepare(self.sid)
        self.repo.finalize(self.user,self.sid,decision,terminal,like_observable=True)
        with self.connect() as conn:
            conn.execute('ALTER TABLE auth.users ADD COLUMN IF NOT EXISTS created_at timestamptz DEFAULT now()')
            conn.execute('ALTER TABLE interactions ADD COLUMN IF NOT EXISTS received_at timestamptz DEFAULT now()')
        app = FastAPI()
        app.include_router(observatory.router())
        client = TestClient(app,base_url='http://localhost',client=('127.0.0.1',12345))
        with patch.dict('os.environ',{'ATARAXIA_OBSERVATORY':'1'}), patch.object(observatory,'get_connection',self.connect):
            observatory.heartbeat(self.user,self.sid)
            response = client.get('/observatory/profiles')
            self.assertEqual(response.status_code,200)
            self.assertNotIn(str(self.user),response.text)
            current = next(p for p in response.json() if any(s['id']==str(self.sid) for s in p['sessions']))
            self.assertTrue(current['online'])
            history = client.get(f'/observatory/history/{self.sid}').json()
            self.assertEqual([e['kind'] for e in history],['recommendation','display','feedback'])
            self.assertEqual(len(history[0]['features'][0]),19)
            with self.connect() as conn:
                conn.execute('UPDATE sessions SET ended_at=now() WHERE session_id=%s',(self.sid,))
            profiles = client.get('/observatory/profiles').json()
            self.assertFalse(next(p for p in profiles if p['name']==current['name'])['online'])
