import React,{useEffect,useState} from 'react';
import {createRoot} from 'react-dom/client';
import { Activity, AudioLines, CirclePlay, Cpu, Moon, Search, Sun, Users } from 'lucide-react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Button, Panel } from './ui';
import '@fontsource-variable/inter';
import './style.css';

type State={fatigue:number; recovery:number;progress:number;category:Record<string,number>;affect:number[];semantic?:number;affective?:number;stm_drift?:number;ltm_drift?:number};
type Row={id:number;session:string;kind:string;time:string;decision?:string;video?:string;title?:string;category?:string;action?:number;scores?: (number|null)[];mask?:boolean[];names?:string[];features?:(number[]|null)[];pools?:{video:string;relevance:number}[][];pre?:State;post?:State;feedback?:{watch_duration:number;watch_ratio:number;liked:boolean|null;completed:boolean;immediate_pass:boolean};reward?:Record<string,number>;exclusion?:{configured_window:number;effective_window:number;excluded_videos:number;remaining_eligible:number;history_ms?:number;reason:string|null}|null;api_ms?:number;retrieval_ms?:number;score_ms?:number;reason?:string};
const actions=['Current','Stable','Recovery','Diverse'];
const fmt=(x?:number|null)=>x==null?'—':x.toFixed(3);
function App(){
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
       setRows(prev=>[...(reset<0?prev:[]),...incoming].slice(-1024));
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
 const sessions=selected?.sessions??[];
 const sid=session||sessions.find(s=>s.state==='Active')?.id||sessions[0]?.id;
 useEffect(()=>{
  if(!sid)return;
  const abort=new AbortController();
  void fetch('/observatory/history/'+sid,{signal:abort.signal})
   .then(r=>r.ok?r.json():[]).then(setHistory).catch(()=>{});
  return ()=>abort.abort();
 },[sid]);
 const live=rows.filter(r=>r.session===sid);
 const timeline=[...history.filter(r=>r.session===sid&&!live.some(e=>e.kind===r.kind&&e.decision===r.decision)),...live]
   .sort((a,b)=>Date.parse(a.time)-Date.parse(b.time));
 const decisions=timeline.filter(r=>r.kind==='recommendation');
 const displayed=timeline.filter(r=>r.kind==='display').at(-1);
 const pick=decisions.find(r=>r.decision===(decision||displayed?.decision))||decisions.at(-1);
 const exclusion=timeline.at(-1)?.kind==='exhaustion' && !decision ? timeline.at(-1)?.exclusion : pick?.exclusion;
 const outcome=timeline.find(r=>r.kind==='feedback'&&r.decision===pick?.decision);
 const chart=timeline.filter(r=>r.reward);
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
   metric==='semantic penalty'?-.2*r.reward!.semantic_cost:
   metric==='affective penalty'?-.2*r.reward!.affective_cost:
   r.reward?.[metric]??r.post?.[metric as 'fatigue'|'stm_drift'|'ltm_drift']??null}));
 function inspect(id=''){setDecision(id);setClip('');setPreviewStatus('');setArm(-1);}
 return <div className="shell">
  <aside className="sidebar">
   <div className="brand"><Activity size={18}/><div><strong>Ataraxia</strong><small>Recommendation Observatory</small></div></div>
   <div className="sidebar-tools">
    <h2><Users size={15}/> Profiles <span>{profiles.length}</span></h2>
    <label className="search"><Search size={15}/><input aria-label="Search profiles" placeholder="Search profiles" value={search} onChange={e=>setSearch(e.target.value)}/></label>
    <div className="segments" aria-label="Profile status filters">{['All','Online','Offline'].map(f=><button key={f} aria-pressed={filter===f} onClick={()=>setFilter(f)}>{f}</button>)}</div>
   </div>
   <div className="profile-list">
    {directoryStatus&&<p role="status" className="muted">{directoryStatus}</p>}
    {!directoryStatus&&!visible.length&&<p className="muted">No matching profiles</p>}
    {visible.map(p=><button key={p.name} aria-pressed={p.name===profile} onClick={()=>{setProfile(p.name);setSession('');inspect();}}>
     <strong>{p.name}</strong><span className="presence"><i data-live={status==='Live'&&p.online}/>{status==='Live'?(p.online?'Online':'Offline'):'Disconnected'}</span>
     <small>{p.last_active?new Date(p.last_active).toLocaleString():'No recorded activity'}</small>
    </button>)}
   </div>
  </aside>
  <main>
   <header><div><small>Observatory / Sessions</small><h1>{selected?.name??'Session overview'}</h1></div>
    <div className="toolbar"><span className="presence" role="status"><i data-live={status==='Live'}/>{status}</span>
     <Button aria-label={theme==='dark'?'Switch to light theme':'Switch to dark theme'} onClick={()=>setTheme(theme==='dark'?'light':'dark')}>{theme==='dark'?<Sun size={16}/>:<Moon size={16}/>}</Button>
    </div>
   </header>
   <div className="session-bar"><label htmlFor="session">Session</label><select id="session" value={sid||''} onChange={e=>{setSession(e.target.value);inspect();}}>
    {!sid&&<option value="">{selected?'No recorded sessions':'Select a profile'}</option>}
    {sessions.map(s=><option key={s.id} value={s.id}>{status==='Live'?s.state:'Disconnected'} · {new Date(s.last_active).toLocaleString()} · {s.id.slice(0,8)}</option>)}
   </select></div>
   <div className="inspector">
    <Panel><h2><CirclePlay size={16}/> Feed monitor</h2><div className="panel-body">
     <p className="muted">Displayed <strong>{displayed?.video??'—'}</strong></p>
     <div className="preview">{clip?<video key={clip} src={clip} controls playsInline/>:
      <div><CirclePlay size={26}/><Button disabled={!pick?.video||previewStatus==='Loading preview…'} onClick={()=>void preview()}>Load preview</Button><small role="status">{previewStatus}</small></div>}</div>
     <h3>{pick?.title??pick?.video??'Waiting for a decision'}</h3><p className="muted">{[pick?.category,pick?.video].filter(Boolean).join(' · ')}</p>
     <dl><dt>Watch time</dt><dd>{fmt(outcome?.feedback?.watch_duration)} s</dd><dt>Watch ratio</dt><dd>{fmt(outcome?.feedback?.watch_ratio)}</dd><dt>Liked</dt><dd>{outcome?.feedback?.liked==null?'—':outcome.feedback.liked?'Yes':'No'}</dd><dt>Departure</dt><dd>{outcome?.feedback?(outcome.feedback.completed?'Completed':outcome.feedback.immediate_pass?'Immediate pass':'Skip'):'—'}</dd></dl>
    </div></Panel>
    <Panel><h2><Cpu size={16}/> Policy inspector</h2><div className="panel-body">
     <select aria-label="Decision" value={decision} onChange={e=>inspect(e.target.value)}><option value="">Follow live</option>{decisions.map(d=><option key={d.id} value={d.decision}>{d.video} · {d.decision?.slice(0,8)}</option>)}</select>
     <p className="mono muted">{pick?.decision??'No decision recorded'}</p>
     {actions.map((name,i)=><details key={name}><summary><b>{name}</b><span>{pick?.action===i?'Selected · ':''}{pick?.mask?.[i]===false?'Masked':fmt(pick?.scores?.[i])}</span></summary>
      {pick?.pools?.[i]?.length?pick.pools[i].map(v=><div className="candidate" key={v.video}>{v.video}<span>{fmt(v.relevance)}</span></div>):<p className="muted">{pick?.pools?'No eligible candidates':'Pool telemetry unavailable'}</p>}</details>)}
     <h3>Model inputs</h3><select aria-label="Feature action" value={arm} onChange={e=>setArm(Number(e.target.value))}><option value={-1}>Selected arm</option>{actions.map((a,i)=><option key={a} value={i}>{a}</option>)}</select>
     <dl>{pick?.names?.map((n,i)=><React.Fragment key={n}><dt>{n.replaceAll('_',' ')}</dt><dd>{fmt(pick.features?.[featureArm]?.[i])}</dd></React.Fragment>)}</dl>
    </div></Panel>
    <Panel><h2><AudioLines size={16}/> User state</h2><div className="panel-body">{([['Pre-decision',pick?.pre],['Post-feedback',outcome?.post]] as const).map(([label,s])=><div key={label}><h3>{label}</h3>{s?<><dl>{Object.entries({fatigue:s.fatigue,recovery:s.recovery,progress:s.progress,'semantic cost':s.semantic,'affective cost':s.affective,'STM drift':s.stm_drift,'LTM drift':s.ltm_drift,valence:s.affect[0],arousal:s.affect[1]}).map(([n,v])=><React.Fragment key={n}><dt>{n}</dt><dd>{fmt(v)}</dd></React.Fragment>)}</dl>
     <details><summary>Category exposure</summary>{Object.entries(s.category).map(([n,v])=><div className="candidate" key={n}>{n}<span>{fmt(v)}</span></div>)}</details><details><summary>Emotion exposure</summary>{['Joy','Sadness','Anger','Fear','Surprise','Disgust','Calm','Neutral'].map((n,i)=><div className="candidate" key={n}>{n}<span>{fmt(s.affect[i+2])}</span></div>)}</details></>:<p className="muted">{pick?'State telemetry unavailable':'No decision selected'}</p>}</div>)}</div></Panel>
   </div>
   <div className="lower">
    <Panel><h2>Session analytics</h2><div className="panel-body"><select aria-label="Chart metric" value={metric} onChange={e=>setMetric(e.target.value)}>{['scalar_reward','engagement_reward','semantic penalty','affective penalty','fatigue','stm_drift','ltm_drift'].map(m=><option key={m} value={m}>{m.replaceAll('_',' ')}</option>)}</select>
     <div className="chart">{series.some(p=>p.value!=null)?<ResponsiveContainer width="100%" height="100%"><AreaChart data={series} onClick={e=>{const index=Number(e?.activeTooltipIndex);if(series[index]?.decision)inspect(series[index].decision);}}><CartesianGrid vertical={false} stroke="var(--border)"/><XAxis dataKey="step" tick={{fill:'var(--muted)',fontSize:11}}/><YAxis width={42} tick={{fill:'var(--muted)',fontSize:11}}/><Tooltip formatter={v=>fmt(Number(v))} contentStyle={{background:'var(--panel)',borderColor:'var(--border)',color:'var(--text)'}}/><Area type="linear" dataKey="value" stroke="var(--accent)" fill="var(--accent)" fillOpacity={0.12} isAnimationActive={false}/></AreaChart></ResponsiveContainer>:<p className="muted">No finalized data for this metric</p>}</div>
     <div className="distribution">{actions.map((a,i)=><span key={a}>{a} <strong>{decisions.filter(d=>d.action===i).length}</strong></span>)}</div></div>
    </Panel>
    {exclusion && <Panel><h2>Video exclusions</h2><div className="timings"><span>Session window <b>{exclusion.effective_window} / {exclusion.configured_window}</b></span><span>Excluded <b>{exclusion.excluded_videos}</b></span><span>Remaining <b>{exclusion.remaining_eligible}</b></span><span>History query <b>{fmt(exclusion.history_ms)} ms</b></span>{exclusion.reason && <span>{exclusion.reason.replaceAll('_',' ')}</span>}</div></Panel>}
    <Panel><h2>Event timeline</h2><div className="timings"><span>API <b>{fmt(pick?.api_ms)} ms</b></span><span>Retrieval + state <b>{fmt(pick?.retrieval_ms)} ms</b></span><span>Scoring <b>{fmt(pick?.score_ms)} ms</b></span></div>
     <div className="timeline">{!timeline.length&&<p className="muted">No events in this session</p>}{[...timeline].reverse().map(r=><button key={r.id} onClick={()=>r.decision&&inspect(r.decision)}><time>{new Date(r.time).toLocaleTimeString()}</time><b>{r.kind.replaceAll('_',' ')}</b><span>{r.video||r.reason}</span></button>)}</div>
    </Panel>
   </div>
  </main>
 </div>;
}
createRoot(document.getElementById('root')!).render(<App/>);
