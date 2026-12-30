// Where to look: which one structure explains the marks of the examination (increment 180). No probabilities: only
// "explains", "does not explain" and "does not fit". Pure functions, no page needed: the tests run them in node.
// marks: {"foot_up|L":"bad", "r_ankle|L":"low", "sudden|M":"bad"}; values: ok, bad, low, high
const other=s=>s==='L'?'R':'L',SIDE={L:'слева',R:'справа'};
function hypotheses(E){
 const T=Object.entries(E.tests),out=[],bad=t=>t.kind==='reflex'?['low']:['bad'];
 const local=(id,name,kind,use)=>{for(const s of 'LR'){const can={};for(const [k,t] of T)if(use(t))can[k+'|'+s]=bad(t);if(Object.keys(can).length)out.push({id:id+'|'+s,ref:id,name,kind,side:s,where:SIDE[s],can,core:(E.core[id]||[]).map(k=>k+'|'+s)})}};
 for(const [k,n] of Object.entries(E.nerves))local(k,n+(/нерв|ветвь/i.test(n)?'':' нерв'),'nerve',t=>t.nerves.includes(k));
 for(const [k,n] of Object.entries(E.roots))local(k,n,'root',t=>t.roots.includes(k));
 // brain: the opposite side of the body; the forehead and the eyes are spared; reflexes brisk
 const CORE={hand:['fing_ext','fing_abd'],leg:['foot_up','toe_up'],face:['smile']},NAME={hand:'области руки',leg:'области ноги',face:'области лица'};
 for(const h of 'LR')for(const p of ['hand','leg','face']){const s=other(h),can={};
  for(const [k,t] of T){if(t.kind==='sign')continue;if(t.part!==p&&!(p==='hand'&&k==='smile')&&!(p==='face'&&['fing_ext','fing_abd','wrist_ext'].includes(k)))continue;if(['brow','eye','bite','vibration'].includes(k))continue;can[k+'|'+s]=t.kind==='reflex'?['high']:['bad']}
  for(const k of p==='hand'?['hoffmann','tone','fist']:p==='leg'?['babinski','clonus','tone']:['hoffmann'])can[k+'|'+s]=['bad'];
  can['eeg|'+h]=['bad'];can['sudden|M']=['bad'];if(p!=='leg')can['speech|M']=['bad'];
  out.push({id:`brain_${p}|${h}`,ref:'brain_'+p,name:'Мозг: кора '+NAME[p],kind:'brain',side:h,where:SIDE[h],can,core:CORE[p].map(k=>k+'|'+s)})}
 // both sides of the body at once
 const both=(id,name,kind,use,core)=>{const can={};for(const [k,t] of T)for(const s of 'LR'){const v=use(k,t);if(v)can[k+'|'+s]=v}for(const m of core.mid||[])can[m+'|M']=['bad'];out.push({id,ref:id,name,kind,side:'M',where:'',can,core:core.t.flatMap(k=>['L','R'].map(s=>k+'|'+s))})};
 both('cord','Спинной мозг','cord',(k,t)=>t.part==='face'||['eeg','fist','slr','tinel_wrist','tinel_elbow','tinel_knee'].includes(k)?null:t.kind==='reflex'?(t.part==='leg'?['high']:['low','high']):['bad'],{t:['babinski'],mid:['saddle','sudden','breath']});
 both('cauda','Корешки конского хвоста','cauda',(k,t)=>t.part==='leg'&&k!=='vibration'?bad(t):k==='slr'?['bad']:null,{t:[],mid:['saddle','sudden']});
 both('poly','Многие нервы сразу (полиневропатия)','poly',(k,t)=>['s_sole','s_foot_edge','s_foot_top','vibration','foot_up','toe_up','foot_down','foot_out','foot_in','s_index','s_middle','s_little','fing_abd','fing_ext','thumb_abd'].includes(k)?['bad']:t.kind==='reflex'?['low']:null,{t:['r_ankle'],mid:['rising','breath']});
 return out}
function rank(E,marks){
 const M=Object.entries(marks).filter(([,v])=>v),found=M.filter(([,v])=>v!=='ok');if(!found.length)return [];
 const sided=new Set(found.map(([k])=>k.split('|')[1]));
 return hypotheses(E).map(h=>{const fits=found.filter(([k,v])=>h.can[k]?.includes(v)).map(x=>x[0]),left=found.filter(([k,v])=>!h.can[k]?.includes(v)).map(x=>x[0]),against=h.core.filter(k=>marks[k]==='ok'),core=h.core.filter(k=>marks[k]&&marks[k]!=='ok').length,spared=Object.keys(h.can).filter(k=>marks[k]==='ok'&&!h.core.includes(k));     // could be spoiled, but is not: weighs less
   // a cause on both sides needs a sign on both sides (or a midline one)
   const whole=h.side!=='M'||(sided.has('L')&&sided.has('R'))||fits.some(k=>k.endsWith('|M'))||(h.id==='cord'&&fits.some(k=>/babinski|clonus/.test(k)));
   return {...h,fits,left,against,spared,coreHit:core,size:Object.keys(h.can).length,ok:whole&&fits.some(k=>!k.endsWith('|M'))||(h.id==='cauda'&&fits.includes('saddle|M'))}})
  .filter(h=>h.ok).sort((a,b)=>a.left.length-b.left.length||a.against.length-b.against.length||a.spared.length-b.spared.length||b.coreHit-a.coreHit||a.size-b.size)}
// the unanswered test that divides the leading causes best
function nextTest(E,marks,list){
 const top=list.length?list.filter(h=>h.left.length===list[0].left.length&&h.against.length===list[0].against.length).slice(0,8):[];
 // a stroke must not wait for the other tests
 if(!marks['sudden|M']&&top.some(h=>h.kind==='brain'))return {key:'sudden|M',yes:top.filter(h=>h.can['sudden|M']).map(h=>h.id),no:top.filter(h=>!h.can['sudden|M']).map(h=>h.id)};
 const lead=top.length>1?top:list.slice(0,4);if(lead.length<2)return null;
 let best=null;const keys=new Set(lead.flatMap(h=>Object.keys(h.can)));
 for(const k of keys){if(marks[k]||k.startsWith('eeg'))continue;const sure=lead.filter(h=>h.core.includes(k)),may=lead.filter(h=>h.can[k]&&!h.core.includes(k)),no=lead.filter(h=>!h.can[k]);
  const opposite=lead.some(h=>h.can[k]?.includes('low'))&&lead.some(h=>h.can[k]?.includes('high')),v=3*Math.min(sure.length,no.length)+Math.min(sure.length+may.length,no.length)+(opposite?2:0)+(lead[0].can[k]?.5:0);
  if(v>0&&(!best||v>best.v))best={key:k,v,yes:(sure.length?sure:may).map(h=>h.id),no:no.map(h=>h.id)}}
 return best}
function urgent(marks){
 const y=k=>marks[k+'|M']==='bad',any=(...a)=>a.some(k=>['L','R'].some(s=>marks[k+'|'+s]&&marks[k+'|'+s]!=='ok')),two=(...a)=>['L','R'].every(s=>a.some(k=>marks[k+'|'+s]&&marks[k+'|'+s]!=='ok')),out=[];
 const weak=any('smile','wrist_ext','fing_ext','fing_abd','elb_ext','sh_abd','foot_up','toe_up','knee_ext','hip_flex','s_face','ring','elb_flex');
 if(y('speech')||(y('sudden')&&weak)||(any('smile')&&any('fing_ext','fing_abd','wrist_ext','elb_ext','sh_abd')))out.push('Возможен инсульт: вызывайте скорую, не дожидаясь остальных проб.');
 if(y('saddle'))out.push('Онемение промежности или нарушение мочеиспускания: возможно сдавление корешков конского хвоста, нужна срочная помощь.');
 if(y('breath')||(y('rising')&&two('foot_up','toe_up','foot_down','knee_ext','r_knee','r_ankle')))out.push('Нарастающая слабость или трудное дыхание: нужна срочная помощь, может отказать дыхание.');
 if(two('babinski','clonus')||(two('foot_up','knee_ext','hip_flex','foot_down')&&any('babinski','clonus')))out.push('Слабы обе ноги и есть признаки поражения спинного мозга: нужен срочный осмотр.');
 return out}
if(typeof module!=='undefined')module.exports={hypotheses,rank,nextTest,urgent};
