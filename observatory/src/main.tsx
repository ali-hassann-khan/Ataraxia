import React,{useEffect,useState} from 'react';
import {createRoot} from 'react-dom/client';
import { Activity, AudioLines, CirclePlay, Cpu, Moon, Search, Sun, Users, LayoutDashboard, Timer } from 'lucide-react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, ReferenceLine, Tooltip, XAxis, YAxis } from 'recharts';
import { Button, Panel } from './ui';
import '@fontsource-variable/inter';
import './style.css';

type State={fatigue:number; recovery:number;progress:number;category:Record<string,number>;affect:number[];semantic?:number;affective?:number;stm_drift?:number;ltm_drift?:number};
type Row={id:number;session:string;kind:string;time:string;decision?:string;video?:string;title?:string;category?:string;action?:number;scores?: (number|null)[];mask?:boolean[];names?:string[];features?:(number[]|null)[];pools?:{video:string;relevance:number}[][];pre?:State;post?:State;provisional?:State;interactions?:string[];feedback?:{watch_duration:number;watch_ratio:number;liked:boolean|null;completed:boolean;immediate_pass:boolean};reward?:Record<string,number>;provisional_reward?:Record<string,number>;exclusion?:{configured_window:number;effective_window:number;excluded_videos:number;remaining_eligible:number;history_ms?:number;reason:string|null}|null;api_ms?:number;retrieval_ms?:number;score_ms?:number;reason?:string;hint_count?:number;hint_capacity?:number;hint_ms?:number};
const actions=['Current','Stable','Recovery','Diverse'];
const sections=[
 ['Overview',LayoutDashboard],['Users & Sessions',Users],['Live Monitor',CirclePlay],
 ['User State',AudioLines],['Decision Explorer',Cpu],['Performance',Timer],
] as const;
type Section=typeof sections[number][0];
const fmt=(x?:number|null)=>x==null?'—':x.toFixed(3);
const tones: Record<string,string> = {
  fatigue:'fatigue', 'semantic cost':'semantic', 'semantic penalty':'semantic',
  'affective cost':'affective', 'affective penalty':'affective', 'STM drift':'stm',
  'LTM drift':'ltm', stm_drift:'stm', ltm_drift:'ltm', recovery:'recovery',
};
const poolTones=['current','stable','recovery','diverse'];

function Sparkline({values}: {values:number[]}) {
  const recent=values.slice(-20);
  if(recent.length<2)return null;
  const low=Math.min(...recent), span=Math.max(...recent)-low || 1;
  const points=recent.map((value,index)=>`${2+96*index/(recent.length-1)},${25-21*(value-low)/span}`).join(' ');
  return <svg className="sparkline" viewBox="0 0 100 28" aria-hidden="true"><polyline points={points}/></svg>;
}
function App(){
 const [section,setSection]=useState<Section>('Overview');
 const [range,setRange]=useState(0);
 const [sessionFilter,setSessionFilter]=useState('All');
 const [theme,setTheme]=useState(()=>localStorage.getItem('observatory-theme')||'dark');
 const [directoryStatus,setDirectoryStatus]=useState('Loading profiles…');
 const [previewStatus,setPreviewStatus]=useState('');
 useEffect(()=>{document.documentElement.dataset.theme=theme;localStorage.setItem('observatory-theme',theme);},[theme]);
 const [profiles,setProfiles]=useState<{name:string;online:boolean;last_active:string|null;sessions:{id:string;state:string;last_active:string}[]}[]>([]);
 const [profile,setProfile]=useState(''),[filter,setFilter]=useState('All'),[search,setSearch]=useState('');
 const [history,setHistory]=useState<Row[]>([]);
 const [rows,setRows]=useState<Row[]>([]),[status,setStatus]=useState('Disconnected'),[session,setSession]=useState(''),[decision,setDecision]=useState(''),[clip,setClip]=useState(''),[arm,setArm]=useState(-1),[metric,setMetric]=useState('scalar_reward');
 useEffect(()=>{

  const controller=new AbortController();
  let cursor=0;
  async function connect(){
   while(!controller.signal.aborted){
    try{
     const r=await fetch('/observatory/events?after='+cursor,{signal:controller.signal});
     if(r.status===403||r.status===404){setStatus(r.status===403?'Local access only':'Observatory disabled');return;}
     if(!r.ok||!r.body)throw Error();
     setStatus('Live');
     const reader=r.body.getReader(), decoder=new TextDecoder();let rest='';
     while(true){
      const chunk=await reader.read(); if(chunk.done)break;
      rest+=decoder.decode(chunk.value,{stream:true});const frames=rest.split('\n\n');rest=frames.pop()!;
      const batch=frames.filter(x=>x.startsWith('data: ')).map(x=>JSON.parse(x.slice(6)) as Row);
      if(batch.length){
       const reset=batch.findIndex(r=>r.kind==='reset');
       const incoming=reset<0?batch:batch.slice(reset+1);
       cursor=incoming.at(-1)?.id??0;
       setRows(prev=>[...(reset<0?prev.filter(row=>!incoming.some(next=>next.id===row.id)):[]),...incoming].slice(-1024));
      }
     }
    }catch{if(controller.signal.aborted)return;}
    if(!controller.signal.aborted){setStatus('Reconnecting');await new Promise(r=>setTimeout(r,1200));}
   }
  }
  void connect();return ()=>controller.abort();
 },[]);
 useEffect(()=>{
  const abort=new AbortController();
  async function poll(){try{
   const r=await fetch('/observatory/profiles',{signal:abort.signal});
   if(r.ok){setProfiles(await r.json());setDirectoryStatus('');}
   else setDirectoryStatus('Profile directory unavailable');
  }catch{if(!abort.signal.aborted)setDirectoryStatus('Profile directory unavailable');}}
  void poll(); const timer=setInterval(poll,4000);
  return ()=>{abort.abort();clearInterval(timer);};
 },[]);
 const selected=profiles.find(p=>p.name===profile);
 const sessions=(selected?.sessions??[]).filter(s=>sessionFilter==='All'||s.state===sessionFilter);
 const sid=sessions.find(s=>s.id===session)?.id||sessions.find(s=>s.state==='Active')?.id||sessions[0]?.id;
 useEffect(()=>{
  if(!sid)return;
  const abort=new AbortController();
  void fetch('/observatory/history/'+sid,{signal:abort.signal})
   .then(r=>r.ok?r.json():[]).then(setHistory).catch(()=>{});
  return ()=>abort.abort();
 },[sid]);
 const [pausedRows,setPausedRows]=useState<Row[]|null>(null);
 const live=(pausedRows??rows).filter(r=>r.session===sid);
 const timeline=[...history.filter(r=>r.session===sid&&!live.some(e=>e.kind===r.kind&&e.decision===r.decision)),...live]
   .sort((a,b)=>Date.parse(a.time)-Date.parse(b.time));
 const lastEventTime=Date.parse(timeline.at(-1)?.time??'');
 const visibleTimeline=range ? timeline.filter(r=>Date.parse(r.time)>=lastEventTime-range*60000) : timeline;
 const decisions=visibleTimeline.filter(r=>r.kind==='recommendation');
 const latencies=decisions.flatMap(row=>row.api_ms==null?[]:[row.api_ms]).sort((a,b)=>a-b);
 const meanLatency=latencies.length?latencies.reduce((a,b)=>a+b,0)/latencies.length:undefined;
 const p95=latencies[Math.ceil(latencies.length*.95)-1];
 const displayed=timeline.filter(r=>r.kind==='display').at(-1);
 const pick=decisions.find(r=>r.decision===(decision||displayed?.decision))||decisions.at(-1);
 const exclusion=timeline.at(-1)?.kind==='exhaustion' && !decision ? timeline.at(-1)?.exclusion : pick?.exclusion;
 const outcome=timeline.find(r=>r.kind==='feedback'&&r.decision===pick?.decision);
 const provisional=outcome?undefined:timeline.filter(r=>r.kind==='provisional'&&r.decision===pick?.decision).at(-1);
 const watch=(outcome??provisional)?.feedback;
 const chart=section==='Performance'?decisions:visibleTimeline.filter(r=>r.reward);
 const playback=[...timeline].reverse().find(r=>r.decision===pick?.decision&&['play','pause','resume'].includes(r.kind));
 const hints=[...timeline].reverse().find(r=>r.decision===pick?.decision&&r.kind==='speculation');
 const reward=outcome?.reward??provisional?.provisional_reward;
 const selectedScores=pick?.scores?.filter((value):value is number=>value!=null)??[];
 const scoreScale=Math.max(...selectedScores.map(Math.abs),.001);
 const featureArm=arm<0?(pick?.action??0):arm;
 useEffect(()=>()=>{if(clip)URL.revokeObjectURL(clip);},[clip]);
 async function preview(){
  const video=pick?.video;
  if(!video)return;
  setClip('');
  setPreviewStatus('Loading preview…');
  try {
   const r=await fetch('/observatory/preview/'+encodeURIComponent(video));
   if(!r.ok)throw Error();
   setClip(URL.createObjectURL(await r.blob()));
   setPreviewStatus('');
  }catch{setPreviewStatus('Preview unavailable');}
 }
 const visible=profiles.filter(p=>p.name.toLowerCase().includes(search.toLowerCase())&&(filter==='All'||p.online===(filter==='Online')));
 const series=chart.map((r,i)=>({step:i+1,decision:r.decision,value:
   section==='Performance'?r.api_ms??null:
   metric==='semantic penalty'?-.2*r.reward!.semantic_cost:
   metric==='affective penalty'?-.2*r.reward!.affective_cost:
   r.reward?.[metric]??r.post?.[metric as 'fatigue'|'stm_drift'|'ltm_drift']??null}));
 const chartTone=tones[metric]??(metric.includes('reward')?'positive':'indigo');
 const hasNegativeReward=section!=='Performance'&&metric.includes('reward')&&series.some(point=>(point.value??0)<0);
 const apiSeries=decisions.flatMap(row=>row.api_ms==null?[]:[row.api_ms]);
 function inspect(id=''){setDecision(id);setClip('');setPreviewStatus('');setArm(-1);}
 return <div className="shell">
  <aside className="sidebar" data-show-profiles={section==='Users & Sessions'||!profile}>
   <div className="brand"><Activity size={18}/><div><strong>Ataraxia</strong><small>Recommendation Observatory</small></div></div>
   <nav className="section-nav" aria-label="Observatory sections">{sections.map(([name,Icon])=>
    <button key={name} aria-current={section===name?'page':undefined} onClick={()=>setSection(name)}><Icon size={16}/>{name}</button>)}</nav>
   <div className="sidebar-tools">
    <h2><Users size={15}/> Profiles <span>{profiles.length}</span></h2>
    <label className="search"><Search size={15}/><input aria-label="Search profiles" placeholder="Search profiles" value={search} onChange={e=>setSearch(e.target.value)}/></label>
    <div className="segments" aria-label="Profile status filters">{['All','Online','Offline'].map(f=><button key={f} aria-pressed={filter===f} onClick={()=>setFilter(f)}>{f}</button>)}</div>
   </div>
   <div className="profile-list">
    {directoryStatus&&<p role="status" className="muted">{directoryStatus}</p>}
    {!directoryStatus&&!visible.length&&<p className="muted">No matching profiles</p>}
    {visible.map(p=><button key={p.name} aria-pressed={p.name===profile} onClick={()=>{setProfile(p.name);setSession('');inspect();setSection('Users & Sessions');}}>
     <strong>{p.name}</strong><span className="presence"><i data-live={status==='Live'&&p.online}/>{status==='Live'?(p.online?'Online':'Offline'):'Disconnected'}</span>
     <small>{p.last_active?new Date(p.last_active).toLocaleString():'No recorded activity'}</small>
    </button>)}
   </div>
  </aside>
  <main>
   <header><div><small>Recommendation Observatory</small><h1>{section}</h1></div>
    <div className="toolbar"><Button onClick={()=>setPausedRows(pausedRows?null:rows)}>{pausedRows?"Resume live":"Pause live"}</Button><span className="presence" role="status"><i data-live={status==='Live'}/>{status}</span>
     <Button aria-label={theme==='dark'?'Switch to light theme':'Switch to dark theme'} onClick={()=>setTheme(theme==='dark'?'light':'dark')}>{theme==='dark'?<Sun size={16}/>:<Moon size={16}/>}</Button>
    </div>
   </header>
   <div className="session-bar"><label htmlFor="session-state">Status</label><select id="session-state" value={sessionFilter} onChange={e=>{setSessionFilter(e.target.value);setSession('');inspect();}}><option>All</option><option>Active</option><option>Inactive</option><option>Closed</option></select><label htmlFor="session">Session</label><select id="session" value={sid||''} onChange={e=>{setSession(e.target.value);inspect();}}>
    {!sid&&<option value="">{selected?'No recorded sessions':'Select a profile'}</option>}
    {sessions.map(s=><option key={s.id} value={s.id}>{status==='Live'?s.state:'Disconnected'} · {new Date(s.last_active).toLocaleString()} · {s.id.slice(0,8)}</option>)}
   </select><label htmlFor="time-range">Range</label><select id="time-range" value={range} onChange={e=>setRange(Number(e.target.value))}><option value={0}>Entire session</option><option value={5}>Last 5 min of activity</option><option value={15}>Last 15 min of activity</option><option value={60}>Last hour of activity</option></select></div>
   {section==='Users & Sessions' && <Panel><h2>{selected?.name??'Select a profile'}</h2><div className="panel-body">{directoryStatus==='Loading profiles…'?<div className="skeleton" role="status" aria-label="Loading profiles"/>:sessions.length?sessions.map(s=><button className="session-row" key={s.id} aria-pressed={sid===s.id} onClick={()=>{setSession(s.id);inspect();}}><b>{s.state}</b><span>{new Date(s.last_active).toLocaleString()}</span><code>{s.id.slice(0,8)}</code></button>):<p className="muted">No sessions match the current filters.</p>}</div></Panel>}
   <div className="overview-strip" hidden={section!=='Overview'&&section!=='Performance'}>
    <div className="kpi" data-tone="recovery"><small><Users size={13}/> Online profiles</small><strong>{profiles.filter(p=>p.online).length}</strong></div>
    <div className="kpi" data-tone="current"><small><Activity size={13}/> Session recommendations</small><strong>{decisions.length}</strong><Sparkline values={decisions.map((_,i)=>i+1)}/></div>
    <div className="kpi" data-tone="indigo"><small><Timer size={13}/> Mean recommendation latency</small><strong>{meanLatency==null?'—':`${fmt(meanLatency)} ms`}</strong><Sparkline values={apiSeries}/></div>
    <div className="kpi" data-tone="stable"><small><Timer size={13}/> P95 recommendation latency</small><strong>{p95==null?'—':`${fmt(p95)} ms`}</strong></div>
   </div>
   <div className="inspector" data-section={section}>
    <div hidden={section!=='Overview'&&section!=='Live Monitor'}><Panel><h2><CirclePlay size={16}/> Feed monitor</h2><div className="panel-body">
     <p className="muted">{playback?(playback.kind==='pause'?'Paused · ':'Playing · '):''}Displayed <strong>{displayed?.video??'—'}</strong></p>
     <div className="preview">{clip?<video key={clip} src={clip} controls playsInline/>:
      <div><CirclePlay size={26}/><Button disabled={!pick?.video||previewStatus==='Loading preview…'} onClick={()=>void preview()}>Load preview</Button><small role="status">{previewStatus}</small></div>}</div>
     <h3>{pick?.title??pick?.video??'Waiting for a decision'}</h3><p className="muted">{[pick?.category,pick?.video].filter(Boolean).join(' · ')}</p>
     <p className="muted">{outcome?"Finalized":provisional?"Live · provisional":"Waiting for playback feedback"}</p>
     {watch && <div className="watch-progress" role="progressbar" aria-label="Watch ratio" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(watch.watch_ratio*100)}><div style={{width:`${watch.watch_ratio*100}%`}}/></div>}
     <dl><dt>Watch time</dt><dd>{fmt(watch?.watch_duration)} s</dd><dt>Watch ratio</dt><dd>{fmt(watch?.watch_ratio)}</dd><dt>Liked</dt><dd>{watch?.liked==null?'—':watch.liked?'Yes':'No'}</dd>{provisional?.provisional_reward && <><dt>Projected engagement</dt><dd>{fmt(provisional.provisional_reward.engagement_reward)}</dd><dt>Projected scalar reward</dt><dd>{fmt(provisional.provisional_reward.scalar_reward)}</dd></>}<dt>Departure</dt><dd>{outcome?.feedback?(outcome.feedback.completed?'Completed':outcome.feedback.immediate_pass?'Immediate pass':'Skip'):'—'}</dd></dl>
    </div></Panel></div>
    <div hidden={section!=='Overview'&&section!=='Decision Explorer'}><Panel><h2><Cpu size={16}/> Policy inspector</h2><div className="panel-body">
     <select aria-label="Decision" value={decision} onChange={e=>inspect(e.target.value)}><option value="">Follow live</option>{decisions.map(d=><option key={d.id} value={d.decision}>{d.video} · {d.decision?.slice(0,8)}</option>)}</select>
     <p className="mono muted">{pick?.decision??'No decision recorded'}</p>
     {actions.map((name,i)=><details key={name} className="pool-card" data-tone={poolTones[i]} data-winner={pick?.action===i}><summary><b><i className="pool-dot"/>{name}</b><span>{pick?.pools?.[i]?.length??'—'} candidates · {pick?.action===i?'Selected · ':''}{pick?.mask?.[i]===false?'Masked':fmt(pick?.scores?.[i])}</span></summary>
      {pick?.scores?.[i]!=null&&<div className="score-track" title={`LinUCB score: ${fmt(pick.scores[i])}`}><i style={{width:`${50*Math.abs(pick.scores[i])/scoreScale}%`}} data-negative={pick.scores[i]<0}/></div>}{pick?.pools?.[i]?.length?pick.pools[i].map(v=><div className="candidate" key={v.video}>{v.video}<span>{fmt(v.relevance)}</span></div>):<p className="muted">{pick?.pools?'No eligible candidates':'Pool telemetry unavailable'}</p>}</details>)}
     <details><summary>Model inputs</summary><select aria-label="Feature action" value={arm} onChange={e=>setArm(Number(e.target.value))}><option value={-1}>Selected arm</option>{actions.map((a,i)=><option key={a} value={i}>{a}</option>)}</select>
     <dl>{pick?.names?.map((n,i)=><React.Fragment key={n}><dt>{n.replaceAll('_',' ')}</dt><dd>{fmt(pick.features?.[featureArm]?.[i])}</dd></React.Fragment>)}</dl></details>
    </div></Panel></div>
    <div hidden={section!=='Overview'&&section!=='User State'}><Panel><h2><AudioLines size={16}/> User state</h2><div className="panel-body">{([['Pre-decision',pick?.pre],['Live provisional',provisional?.provisional],['Post-feedback',outcome?.post]] as const).map(([label,s])=><div key={label} className="state-block" data-stage={label==='Live provisional'?'provisional':label==='Post-feedback'?'committed':'reference'}><h3>{label}</h3>{s?<><dl>{Object.entries({fatigue:s.fatigue,recovery:s.recovery,progress:s.progress,'semantic cost':s.semantic,'affective cost':s.affective,'STM drift':s.stm_drift,'LTM drift':s.ltm_drift,valence:s.affect[0],arousal:s.affect[1]}).map(([n,v])=><React.Fragment key={n}><dt data-tone={tones[n]}>{n}</dt><dd data-tone={n==='fatigue'&&v!=null&&v>=.7?'negative':tones[n]}>{fmt(v)}</dd></React.Fragment>)}</dl>
     <details><summary>Category exposure</summary>{Object.entries(s.category).map(([n,v])=><div className="candidate" key={n}>{n}<span>{fmt(v)}</span></div>)}</details><details><summary>Emotion exposure</summary>{['Joy','Sadness','Anger','Fear','Surprise','Disgust','Calm','Neutral'].map((n,i)=><div className="candidate" key={n}>{n}<span>{fmt(s.affect[i+2])}</span></div>)}</details></>:<p className="muted">{pick?'State telemetry unavailable':'No decision selected'}</p>}</div>)}</div></Panel></div>
   </div>
   <div className="lower">
    {(section==='Overview'||section==='Live Monitor'||section==='User State')&&<Panel><h2>Reward breakdown</h2><div className="panel-body"><small>{outcome?'Committed':reward?'Provisional projection':'Awaiting feedback'}</small>{reward&&<dl>{Object.entries({Engagement:reward.engagement_reward,'Semantic penalty':-.2*reward.semantic_cost,'Affective penalty':-.2*reward.affective_cost,'Scalar reward':reward.scalar_reward}).map(([label,value])=><React.Fragment key={label}><dt>{label}</dt><dd data-tone={value<0?'negative':value>0?'positive':undefined}>{value>0?'+':''}{fmt(value)}</dd></React.Fragment>)}</dl>}</div></Panel>}
    {(section==='Live Monitor'||section==='Performance')&&<Panel><h2>Speculative buffer</h2><div className="panel-body">{hints?<dl><dt>Signed hints</dt><dd>{hints.hint_count} / {hints.hint_capacity}</dd><dt>Prediction latency</dt><dd>{fmt(hints.hint_ms)} ms</dd></dl>:<p className="muted">No hint telemetry for this decision.</p>}</div></Panel>}
    {(section==='Overview'||section==='User State'||section==='Performance')&&<Panel><h2>{section==='Performance'?'Recommendation latency (ms)':'Session analytics'}</h2><div className="panel-body">{section!=='Performance'&&<select aria-label="Chart metric" value={metric} onChange={e=>setMetric(e.target.value)}>{['scalar_reward','engagement_reward','semantic penalty','affective penalty','fatigue','stm_drift','ltm_drift'].map(m=><option key={m} value={m}>{m.replaceAll('_',' ')}</option>)}</select>}
     <div className="chart" data-tone={section==='Performance'?'indigo':chartTone}>{series.some(p=>p.value!=null)?<ResponsiveContainer width="100%" height="100%"><AreaChart data={series} onClick={e=>{const index=Number(e?.activeTooltipIndex);if(series[index]?.decision)inspect(series[index].decision);}}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="step" tick={{fill:'var(--muted)',fontSize:11}}/><YAxis width={42} tick={{fill:'var(--muted)',fontSize:11}}/><Tooltip formatter={v=>fmt(Number(v))} contentStyle={{background:'var(--panel)',borderColor:'var(--border)',color:'var(--text)'}}/>{hasNegativeReward&&<ReferenceLine y={0} stroke="var(--muted)" strokeDasharray="4 4"/>}<Area name={section==='Performance'?'Latency (ms)':metric.replaceAll('_',' ')} type="linear" dataKey="value" stroke="var(--tone)" fill="var(--tone)" fillOpacity={0.12} dot={({cx,cy,payload})=><circle key={payload.step} cx={cx} cy={cy} r={2.5} fill={hasNegativeReward&&payload.value<0?'var(--negative)':'var(--tone)'}/>} isAnimationActive={false}/></AreaChart></ResponsiveContainer>:<p className="muted">No finalized data for this metric</p>}</div>
     <div className="distribution">{actions.map((a,i)=><span key={a} data-tone={poolTones[i]}><i className="pool-dot"/>{a} <strong>{decisions.filter(d=>d.action===i).length}</strong></span>)}</div></div>
    </Panel>}
    {exclusion && (section==='Decision Explorer'||section==='Performance'||section==='Overview') && <Panel><h2>Video exclusions</h2><div className="timings"><span>Session window <b>{exclusion.effective_window} / {exclusion.configured_window}</b></span><span>Excluded <b>{exclusion.excluded_videos}</b></span><span>Remaining <b>{exclusion.remaining_eligible}</b></span><span>History query <b>{fmt(exclusion.history_ms)} ms</b></span>{exclusion.reason && <span>{exclusion.reason.replaceAll('_',' ')}</span>}</div></Panel>}
    {(section==='Overview'||section==='Live Monitor'||section==='Performance')&&<Panel><h2>Event timeline</h2><div className="timings"><span>API <b>{fmt(pick?.api_ms)} ms</b></span><span>Retrieval + state <b>{fmt(pick?.retrieval_ms)} ms</b></span><span>Scoring <b>{fmt(pick?.score_ms)} ms</b></span></div>
     <div className="timeline">{!timeline.length&&<p className="muted">No events in this session</p>}{[...visibleTimeline].reverse().map(r=><button key={r.id} onClick={()=>r.decision&&inspect(r.decision)}><time>{new Date(r.time).toLocaleTimeString()}</time><b>{r.interactions?.join(', ')||r.kind.replaceAll('_',' ')}</b><span>{r.video||r.reason}</span></button>)}</div>
    </Panel>}
   </div>
  </main>
 </div>;
}
createRoot(document.getElementById('root')!).render(<App/>);
