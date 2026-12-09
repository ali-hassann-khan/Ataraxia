const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');
const vm = require('node:vm');

function load(name, extra = {}) {
  const source = fs.readFileSync(path.join(__dirname, '../src/services/', name + '.ts'), 'utf8');
  const code = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText;
  const context = { exports: {}, Response, AbortController, setTimeout, clearTimeout, performance, process: { env: { EXPO_PUBLIC_API_URL: 'http://test.invalid' } }, ...extra };
  vm.runInNewContext(code, context);
  return context.exports;
}
const { FeedClient, mergeCandidates } = load('feed');
const response = (data, status = 200) => new Response(JSON.stringify(data), { status });

test('pages preserve retry cursor and deduplicate without exceeding fifty', async () => {
  const calls = [];
  const client = new FeedClient(async url => {
    calls.push(url);
    if (calls.length === 1) return response({}, 503);
    return response({ videos: [{ video_id: 'a' }], total: 50, next_cursor: 'cursor:5' });
  });
  await client.page('cursor:0');
  assert.equal(calls.length, 2); assert.equal(calls[0], calls[1]);
  assert.equal(mergeCandidates([{ video_id: 'a' }], [{ video_id: 'a' }, { video_id: 'b' }]).length, 2);
  assert.equal(mergeCandidates([], Array.from({ length: 80 }, (_, n) => ({ video_id: String(n) }))).length, 50);
});
test('expired snapshots never silently resample or retry and auth failures do not retry', async () => {
  for (const status of [401, 410]) {
    let calls = 0;
    const client = new FeedClient(async () => { calls++; return response({}, status); });
    await assert.rejects(client.page('old:5')); assert.equal(calls, 1);
  }
});
test('playback URLs cache near use, renew before expiry, and force refresh after errors', async () => {
  let now = 0, calls = 0;
  const client = new FeedClient(async () => { calls++; return response({ video_id: 'a', playback_url: 'https://example.invalid/private', expires_in: 300 }); }, () => now);
  await client.playback('a'); await client.playback('a'); assert.equal(calls, 1);
  now = 271000; await client.playback('a'); assert.equal(calls, 2);
  await client.playback('a', undefined, true); assert.equal(calls, 3);
});
test('first page carries only the first near-playback URL and avoids another request', async () => {
  let calls = 0;
  const client = new FeedClient(async () => {
    calls++;
    return response({ videos: [{ video_id: 'a' }], total: 1, next_cursor: null,
      initial_playback: { video_id: 'a', playback_url: 'https://example.invalid/private', expires_in: 300 } });
  });
  await client.page(null); await client.playback('a'); assert.equal(calls, 1);
});
test('cancelled requests do not fetch or retry; malformed responses rejected', async () => {
  let calls = 0;
  const client = new FeedClient(async () => { calls++; return response({}); });
  const controller = new AbortController(); controller.abort();
  await assert.rejects(client.page(null, controller.signal)); assert.equal(calls, 0);
  await assert.rejects(client.page(null));
  await assert.rejects(client.playback('a'));
});
test('partial background failure retains the already delivered page and resumes same cursor', async () => {
  let broken = true;
  const client = new FeedClient(async url => {
    if (!url.includes('cursor=')) return response({ videos: [{ video_id: 'a' }], total: 2, next_cursor: 'same:1' });
    if (broken) return response({}, 503);
    return response({ videos: [{ video_id: 'b' }], total: 2, next_cursor: null });
  });
  const first = await client.page(null);
  await assert.rejects(client.page(first.next_cursor));
  assert.equal(first.videos.length, 1);
  broken = false;
  const rest = await client.page(first.next_cursor);
  assert.equal(mergeCandidates(first.videos, rest.videos).length, 2);
});

test('API timeout includes slow body download and cancellation stays distinguishable', async () => {
  const { apiFetch } = load('request', { fetch: async (_, options) => ({
    text: () => new Promise((resolve, reject) => options.signal.addEventListener('abort', () => reject(new Error('aborted')))),
  }) });
  await assert.rejects(apiFetch('http://test.invalid', {}, 10), /timed out/);
  const controller = new AbortController();
  const pending = apiFetch('http://test.invalid', { signal: controller.signal }, 1000);
  await new Promise(resolve => setImmediate(resolve)); controller.abort();
  await assert.rejects(pending, error => error.name === 'AbortError');
});

test('legacy authentication retries expired requests independently', async () => {
  const store = new Map([['ataraxia_access_token', 'old'], ['ataraxia_refresh_token', 'refresh']]);
  let refreshes = 0;
  const mockFetch = async (url, options) => {
    if (url.endsWith('/auth/refresh')) {
      refreshes++; await new Promise(resolve => setTimeout(resolve, 10));
      return response({ access_token: 'new', refresh_token: 'rotated' });
    }
    return response({}, options.headers.Authorization === 'Bearer old' ? 401 : 200);
  };
  const auth = load('auth', { fetch: mockFetch, require: name => {

    if (name === './request') return { apiFetch: mockFetch };
    if (name === 'react-native') return { Platform: { OS: 'ios' } };
    if (name === 'expo-secure-store') return {
      getItemAsync: async key => store.get(key) || null,
      setItemAsync: async (key, value) => store.set(key, value), deleteItemAsync: async key => store.delete(key),
    };
    throw new Error('Unexpected dependency');
  } });
  const results = await Promise.all([auth.authenticatedFetch('/a'), auth.authenticatedFetch('/b')]);
  assert.equal(refreshes, 2); assert.equal(results.every(r => r.status === 200), true);
});

test('adaptive cursor follows finalized decision; preload never requests another decision', async () => {
  const requests = [];
  const client = new FeedClient(async path => {
    requests.push(path);
    return response({videos:[{video_id:'a', decision_id:'decision-a'}], strategy:'frozen_linucb_run1',
      total:1, next_cursor:null, media_preload:{video_id:'b', expires_in:300, playback_url:'https://example.invalid/b'}});
  });
  const page = await client.page(null, undefined, 'session-a');
  assert.equal(page.videos[0].decision_id,'decision-a');
  assert.equal(page.next_cursor,null);
  await client.playback('b');
  assert.equal(requests.length,1);
  await client.page(null, undefined,'session-a','decision-a');
  assert.match(requests[1], /session_id=session-a&after=decision-a$/);
});

test('offline adaptive feedback retains decision identity and closes only after acknowledgement', async () => {
  const store = new Map();
  const AsyncStorage = {getItem:async k=>store.get(k) ?? null, setItem:async(k,v)=>store.set(k,v)};
  const {PersistentInteractionQueue} = load('interaction-queue', {require:()=>AsyncStorage});
  const id = 'aaaa1111-0000-4000-8000-000000000001';
  const queue = new PersistentInteractionQueue('fixture');
  await queue.initialize();
  for (const [i,event_type] of ['impression','watch','like','completion','skip'].entries()) {
    await queue.add({event_id:id.slice(0,-1)+i, session_id:id, video_id:'A', event_type,
      occurred_at:new Date().toISOString(),metadata:{decision_id:id,feed_strategy:'frozen_linucb_run1'}});
  }
  await queue.deferClose(id);
  const restored = new PersistentInteractionQueue('fixture');
  await restored.initialize();
  const pending = await restored.getPending();
  assert.equal(pending.length,5);
  assert.ok(pending.every(e=>e.metadata.decision_id===id));
  const closes=[];
  await restored.finishClosures(async s=>closes.push(s));
  assert.equal(closes.length,0);
  await restored.acknowledge(pending.map(e=>e.event_id));
  await restored.finishClosures(async s=>closes.push(s));
  assert.deepEqual(closes,[id]);
});

test('adaptive coordinator handles 100 advances with an independent visible index', async () => {
  const {AdaptiveWindow} = load('adaptive-window');
  const window = new AdaptiveWindow();
  const item = n => ({video_id:'v'+n,decision_id:'d'+n});
  assert.ok(window.append(item(0),0));
  let visible = 0, requests = 0;
  for(let n=1;n<=100;n++){
    visible=n; // native pager reaches the loading slot
    await window.advance('session', async current=>{
      requests++;
      const historical = n > 1;
      if(historical) visible=n-2; // backward swipe while the request is live
      assert.ok(current());
      assert.ok(window.append(item(n),n));
      assert.equal(window.append(item(n),n),false);
      assert.equal(window.isFrontier(item(n-1).decision_id,n+1),false);
      assert.equal(window.isFrontier(item(n).decision_id,n+1),true);
      assert.equal(visible,historical?n-2:n);
    });
  }
  assert.equal(requests,100);
  assert.equal(window.reserveTerminal('d100'),true);
  assert.equal(window.reserveTerminal('d100'),false);
  window.releaseTerminal('d100');
  assert.equal(window.reserveTerminal('d100'),true);
});

test('coalesces a live request, cancels superseded responses and accepts a new retry ID',async()=>{
  const {AdaptiveWindow}=load('adaptive-window');
  const window=new AdaptiveWindow();
  let finish;
  const pending=window.advance('s',async(current,signal)=>{
    await new Promise(resolve=>{finish=resolve;});
    assert.equal(current(),false);
    assert.equal(signal.aborted,true);
  });
  await window.advance('s',()=>assert.fail('duplicate advancement'));
  window.reset();
  await window.advance('s',()=>assert.fail('second in-flight request for session'));
  finish(); await pending;
  await assert.rejects(window.advance('s',async()=>{throw Error('lost response');}));
  await window.advance('s',async current=>{
    assert.ok(current());
    assert.ok(window.append({video_id:'v',decision_id:'new-server-id'},0));
  });
});

test('bounded hint capacity 0/1/2, ignores duplicates and expires stale signed URLs',async()=>{
  for(const cap of [0,1,2]){
    let now=0;
    const requests=[];
    const signed=id=>({video_id:id,playback_url:'https://example.invalid/'+id,expires_in:300});
    const client=new FeedClient(async url=>{
      requests.push(url);
      if(url.includes('/playback')) return response(signed(url.split('/').at(-2)));
      return response({videos:[{video_id:'a',decision_id:'d'}],strategy:'frozen_linucb_run1',total:1,next_cursor:null,
        media_preload:signed('b'),media_preloads:[signed('b'),signed('a'),{...signed('short'),expires_in:10},signed('c')]});
    },()=>now,cap);
    const p=await client.page(null,undefined,'s');
    assert.equal(p.videos[0].media_hints.length,cap);
    await client.playback('b'); await client.playback('c');
    assert.equal(requests.length,3-cap);
    now=280000;
    await client.playback('b');
    assert.equal(requests.length,4-cap);
  }
});

test('a warmed signed URL is reused only after the same session authoritatively selects it',async()=>{
  const signed=(id,suffix)=>({video_id:id,playback_url:'https://example.invalid/'+id+'/'+suffix,expires_in:300});
  const client=new FeedClient(async url=>{
    const after=url.includes('&after=');
    return response({videos:[{video_id:after?'b':'a',decision_id:after?'d2':'d1'}],
      strategy:'frozen_linucb_run1',total:1,next_cursor:null,
      initial_playback:signed(after?'b':'a','fresh'),media_preload:after?null:signed('b','warm')});
  },()=>0);
  await client.page(null,undefined,'s');
  const page=await client.page(null,undefined,'s','d1');
  assert.equal(page.videos[0].decision_id,'d2');
  assert.equal((await client.playback('b')).url,'https://example.invalid/b/warm');
});

test('speculative hints require matching decision, successor versions and exclusion history', async () => {
  for (const [version, revision] of [[2,'same'], [3,'same'], [2,'changed']]) {
    const signed = (video_id, name) => ({ video_id, playback_url:'https://x.test/'+name, expires_in:300 });
    const client = new FeedClient(async url => {
      if (url.includes('media-hints')) return response({session_id:'s',decision_id:'d1',
        successor_versions:[2,1],exclusion_revision:'same',media_preloads:[signed('b','warm'),signed('b','dup'),signed('c','other')]});
      const next=url.includes('after=');
      return response({videos:[{video_id:next?'b':'a',decision_id:next?'d2':'d1'}],
        strategy:'frozen_linucb_run1',total:1,next_cursor:null,state_versions:[version,1],exclusion_revision:revision,
        initial_playback:signed(next?'b':'a','fresh')});
    },()=>0,2,undefined,true);
    await client.page(null,undefined,'s');
    const hints=await client.prefetch('s','d1',new AbortController().signal);
    assert.equal(hints.map(h=>h.video_id).join(','),'b,c');
    await client.page(null,undefined,'s','d1');
    assert.equal((await client.playback('b')).url,'https://x.test/'+(version===2 && revision==='same'?'warm':'fresh'));
  }
});

test('cancelled and failed speculation leave the authoritative feed usable', async () => {
  let attempts=0;
  const client=new FeedClient(async url=>{
    if(url.includes('media-hints')) {attempts++; throw Error('offline');}
    return response({videos:[{video_id:'a',decision_id:'d1'}],strategy:'frozen_linucb_run1',total:1,next_cursor:null});
  },()=>0,2,undefined,true);
  await client.page(null,undefined,'s');
  const signal=new AbortController();
  signal.abort();
  assert.equal((await client.prefetch('s','d1',signal.signal)).length,0);
  assert.equal((await client.prefetch('s','d1',new AbortController().signal)).length,0);
  assert.equal(attempts,1);
  assert.equal((await client.page(null,undefined,'s')).videos[0].decision_id,'d1');
});
