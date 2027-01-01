// Where to look: which one structure explains the marks of the examination (increment 180). No probabilities: only
// "explains", "does not explain" and "does not fit". Pure functions, no page needed: the tests run them in node.
// marks: {"foot_up|L":"bad", "r_ankle|L":"low", "sudden|M":"bad"}; values: ok, bad, low, high
const other=s=>s==='L'?'R':'L',SIDE={L:'слева',R:'справа'};
function hypotheses(E){
 const T=Object.entries(E.tests),out=[],bad=t=>t.kind==='reflex'?['low']:['bad'];
 const local=(id,name,kind,use)=>{for(const s of 'LR'){const can={};for(const [k,t] of T)if(use(t))can[k+'|'+s]=bad(t);if(Object.keys(can).length)out.push({id:id+'|'+s,ref:id,name,kind,side:s,where:SIDE[s],can,core:(E.core[id]||[]).map(k=>k+'|'+s)})}};
 for(const [k,n] of Object.entries(E.nerves))local(k,n+(/нерв|ветвь/i.test(n)?'':' нерв'),'nerve',t=>t.nerves.includes(k));
 for(const s of 'LR')for(const h of out)if(h.id==='trigeminal|'+s)h.can['face_pain|'+s]=['bad'];
 for(const [k,n] of Object.entries(E.roots))local(k,n,'root',t=>t.roots.includes(k));
 // brain: the opposite side of the body; the forehead and the eyes are spared; reflexes brisk
 const CORE={hand:['fing_ext','fing_abd'],leg:['foot_up','toe_up'],face:['smile']},NAME={hand:'области руки',leg:'области ноги',face:'области лица'};
 for(const h of 'LR')for(const p of ['hand','leg','face']){const s=other(h),can={};
  for(const [k,t] of T){if(t.kind==='sign')continue;if(t.part!==p&&!(p==='hand'&&k==='smile')&&!(p==='face'&&['fing_ext','fing_abd','wrist_ext'].includes(k)))continue;if(['brow','eye','bite','vibration'].includes(k))continue;can[k+'|'+s]=t.kind==='reflex'?['high']:['bad']}
  for(const k of p==='hand'?['hoffmann','tone','fist']:p==='leg'?['babinski','clonus','tone']:['hoffmann'])can[k+'|'+s]=['bad'];
  can['eeg|'+h]=['bad'];can['sudden|M']=['bad'];can['seizure|M']=['bad'];if(p!=='leg')can['speech|M']=['bad'];
  out.push({id:`brain_${p}|${h}`,ref:'brain_'+p,name:'Мозг: кора '+NAME[p],kind:'brain',side:h,where:SIDE[h],can,core:CORE[p].map(k=>k+'|'+s)})}
 const half=(id,name,kind,s,can,core,need)=>out.push({id:`${id}|${s}`,ref:id,name,kind,side:s,where:SIDE[s],can,core,need});
 const all=(s,f)=>{const c={};for(const [k,t] of T){const v=f(k,t);if(v)c[k+'|'+s]=v}return c},limb=(k,t)=>t.part==='hand'||t.part==='leg',central=(k,t)=>t.kind==='reflex'?['high']:limb(k,t)||k==='smile'?['bad']:null;
 for(const h of 'LR'){const s=other(h),sg=(l,x)=>Object.fromEntries(l.map(k=>[k+'|'+x,['bad']])),mid=l=>sg(l,'M');
  half('capsule','Мозг: глубокие пути к мышцам (внутренняя капсула)','deep',h,{...all(s,(k,t)=>t.kind==='sense'||k==='vibration'?null:central(k,t)),...sg(['babinski','hoffmann','clonus','tone','tongue','fist'],s),...mid(['sudden','speech'])},['smile','fing_ext','foot_up'].map(k=>k+'|'+s),f=>new Set(f.map(k=>E.tests[k.split('|')[0]]).filter(t=>t&&t.kind==='power').map(t=>t.part)).size>1);
  half('hemisphere','Мозг: большая часть полушария','deep',h,{...all(s,(k,t)=>t.kind==='sense'&&k!=='vibration'?['bad']:central(k,t)),...sg(['babinski','hoffmann','clonus','tone','fist','neglect','field'],s),...sg(['eeg'],h),...mid(['sudden','speech','seizure','passed'])},['smile','fing_ext'].map(k=>k+'|'+s),f=>f.some(k=>/^(speech|neglect|field)/.test(k))&&new Set(f.map(k=>E.tests[k.split('|')[0]]).filter(t=>t&&t.kind==='power').map(t=>t.part)).size>1);
  half('thalamus','Мозг: таламус','deep',h,{...all(s,(k,t)=>t.kind==='sense'?['bad']:null),...sg(['pain_arm','pain_leg','ataxia_arm'],s),...mid(['sudden'])},['s_face','s_index','s_foot_top'].map(k=>k+'|'+s));
  half('brain_vision','Мозг: зрительная кора','brain',h,{...sg(['field'],s),...sg(['eeg'],h),...mid(['sudden','seizure'])},['field|'+s]);
  half('brain_space','Мозг: теменная кора','brain',h,{...all(s,(k,t)=>t.kind==='sense'&&k!=='vibration'?['bad']:null),...sg(['neglect','field'],s),...sg(['eeg'],h),...mid(['sudden','seizure'])},['neglect|'+s],f=>f.some(k=>/neglect|field/.test(k))||new Set(f.map(k=>E.tests[k.split('|')[0]]).filter(Boolean).map(t=>t.part)).size>1);
  // from here the letter is the side of the damage itself
  half('brainstem','Ствол мозга','deep',h,{...all(h,(k,t)=>t.part==='face'?['bad']:null),...all(s,(k,t)=>k==='smile'?null:central(k,t)),...sg(['tongue','ptosis','horner','ataxia_arm','ataxia_leg'],h),...sg(['babinski','hoffmann','clonus','tone','pain_arm','pain_leg'],s),...mid(['sudden','diplopia','breath','speech','vertigo','closed'])},[],f=>(f.some(k=>k.endsWith('|'+h))||f.includes('diplopia|M')||f.includes('breath|M'))&&f.some(k=>k.endsWith('|'+s)||/ataxia|horner/.test(k)));
  half('oculomotor','Глазодвигательный нерв','nerve',h,{...sg(['ptosis','pupil'],h),...mid(['diplopia','headache','sudden'])},['ptosis|'+h],f=>f.includes('pupil|'+h)||(f.includes('ptosis|'+h)&&(f.includes('diplopia|M')||f.includes('headache|M'))));
  half('cerebellum','Мозжечок','deep',h,{...sg(['ataxia_arm','ataxia_leg'],h),...mid(['sudden','speech','diplopia','vertigo','closed','headache'])},['ataxia_arm|'+h]);
  half('cord_half','Половина спинного мозга','cord',h,{...all(h,(k,t)=>limb(k,t)?(t.kind==='reflex'?['high','low']:['bad']):null),...sg(['babinski','clonus','tone','hoffmann','horner'],h),...sg(['pain_leg','pain_arm'],s),...mid(['sudden','level','closed'])},['pain_leg|'+s],f=>f.includes('pain_leg|'+s)&&f.some(k=>k.endsWith('|'+h)));
  const use=(l)=>all(h,(k,t)=>l.includes(k)?(t.kind==='reflex'?['low']:['bad']):null);
  half('plexus_up','Верхняя часть плечевого сплетения','plexus',h,use(['sh_abd','sh_ext','elb_flex','wrist_ext','s_shoulder','s_outer_arm','s_web','r_biceps','r_radius']),['sh_abd','elb_flex','s_outer_arm'].map(k=>k+'|'+h));
  half('plexus_low','Нижняя часть плечевого сплетения','plexus',h,{...use(['ring','thumb_abd','fing_abd','little_flex','fing_ext','s_little','s_inner_arm']),...sg(['horner'],h)},['fing_abd','s_inner_arm','s_little'].map(k=>k+'|'+h));
  half('plexus_leg','Поясничное и крестцовое сплетение','plexus',h,all(h,(k,t)=>t.part==='leg'&&k!=='vibration'?(t.kind==='reflex'?['low']:['bad']):null),[],f=>f.length>3&&f.some(k=>/knee_ext|hip_add|s_thigh|r_knee|hip_flex/.test(k))&&f.some(k=>/foot|toe|r_ankle|s_sole/.test(k)));
 }
 // both sides of the body at once
 const both=(id,name,kind,use,core)=>{const can={};for(const [k,t] of T)for(const s of 'LR'){const v=use(k,t);if(v)can[k+'|'+s]=v}for(const m of core.mid||[])can[m+'|M']=['bad'];out.push({id,ref:id,name,kind,side:'M',where:'',can,own:core.own,need:core.need,core:core.t.flatMap(k=>['L','R'].map(s=>k+'|'+s)).concat(core.own?core.mid.filter(m=>core.own.test(m)&&m!=='level').map(m=>m+'|M'):[])})};
 both('cord','Спинной мозг','cord',(k,t)=>t.part==='face'||['eeg','fist','slr','tinel_wrist','tinel_elbow','tinel_knee','spurling','ptosis','horner','tongue','face_pain','neglect','field','ataxia_arm'].includes(k)?null:t.kind==='reflex'?(t.part==='leg'&&!E.shock?['high']:['low','high']):['bad'],{t:['babinski'],mid:['saddle','sudden','breath','level','closed','chair'],own:/babinski|clonus|level/});
 both('stem_both','Ствол мозга с двух сторон','deep',(k,t)=>['hand','leg'].includes(t.part)&&t.kind!=='sense'&&k!=='vibration'?(t.kind==='reflex'?['high']:['bad']):['smile','tongue','babinski','clonus','tone','hoffmann'].includes(k)?['bad']:null,{t:[],mid:['diplopia','breath','speech','sudden','vertigo'],own:/^$/,need:f=>f.includes('diplopia|M')&&(f.includes('breath|M')||f.includes('speech|M'))&&['L','R'].every(s=>f.some(k=>k.startsWith('babinski|'+s)))});
 both('cauda','Корешки конского хвоста','cauda',(k,t)=>t.part==='leg'&&k!=='vibration'?bad(t):k==='slr'?['bad']:null,{t:[],mid:['saddle','sudden','chair'],own:/saddle/});
 both('poly','Многие нервы сразу (полиневропатия)','poly',(k,t)=>['s_sole','s_foot_edge','s_foot_top','vibration','foot_up','toe_up','foot_down','foot_out','foot_in','s_index','s_middle','s_little','fing_abd','fing_ext','thumb_abd'].includes(k)?['bad']:t.kind==='reflex'?['low']:null,{t:['r_ankle'],mid:['closed']});
 both('small','Тонкие волокна обеих стоп','poly',(k,t)=>['s_sole','s_foot_edge','s_foot_top','pain_leg'].includes(k)?['bad']:null,{t:[],mid:[],own:/^$/,need:f=>['L','R'].every(s=>f.some(k=>['s_sole|'+s,'pain_leg|'+s].includes(k)))&&f.every(k=>!E.tests[k.split('|')[0]]||['sense','sign'].includes(E.tests[k.split('|')[0]].kind))&&!f.some(k=>/^(vibration|babinski|slr)/.test(k)||['saddle|M','level|M','sudden|M'].includes(k))});
 both('acute','Острое воспаление корешков и нервов (синдром Гийена-Барре)','poly',(k,t)=>t.kind==='reflex'?['low']:t.kind==='sign'&&!/ataxia|ptosis/.test(k)||k==='bite'?null:['bad'],{t:['r_knee','r_ankle'],mid:['rising','breath','diplopia','chair','closed']});
 both('combined','Спинной мозг и нервы вместе (например, нехватка B12)','cord',(k,t)=>t.part==='leg'||/babinski|clonus/.test(k)?(t.kind==='reflex'?['low','high']:['bad']):/^s_(index|middle|little)$/.test(k)?['bad']:null,{t:['babinski','vibration'],mid:['closed'],own:/^$/,need:f=>f.some(k=>k.startsWith('babinski'))&&f.some(k=>/^r_ankle/.test(k)&&E.low&&E.low.has(k))});
 both('muscle','Мышцы','muscle',(k,t)=>['sh_abd','sh_ext','elb_flex','elb_ext','hip_flex','hip_add','hip_abd','knee_ext','knee_flex'].includes(k)?['bad']:null,{t:['sh_abd','hip_flex'],mid:['chair','breath'],own:/chair/});
 both('junction','Передача от нерва к мышце (миастения)','muscle',(k,t)=>k==='ptosis'||(t.kind==='power')?['bad']:null,{t:[],mid:['fatigue','diplopia','breath','chair','speech'],own:/fatigue|diplopia/});
 both('neuron','Двигательные нейроны','cord',(k,t)=>t.kind==='power'&&!['brow','eye'].includes(k)||['babinski','hoffmann','clonus','tone'].includes(k)?['bad']:t.kind==='reflex'?['low','high']:null,{t:[],mid:['fasc','breath','speech','chair'],own:/fasc/});
 return out}
function rank(E,marks){if(marks['old|M']){marks={...marks};delete marks['old|M']}
 const M=Object.entries(marks).filter(([,v])=>v),found=M.filter(([,v])=>v!=='ok');if(!found.length)return [];
 E.shock=marks['sudden|M']==='bad'||marks['level|M']==='bad';E.low=new Set(found.filter(x=>x[1]==='low').map(x=>x[0]));
 const sided=new Set(found.map(([k])=>k.split('|')[1]));
 return hypotheses(E).map(h=>{const fits=found.filter(([k,v])=>h.can[k]?.includes(v)).map(x=>x[0]),left=found.filter(([k,v])=>!h.can[k]?.includes(v)).map(x=>x[0]),against=h.core.filter(k=>marks[k]==='ok'&&!(E.shock&&h.id==='cord'&&k.startsWith('babinski'))),core=h.core.filter(k=>marks[k]&&marks[k]!=='ok').length,spared=Object.keys(h.can).filter(k=>marks[k]==='ok'&&!h.core.includes(k));     // could be spoiled, but is not: weighs less
   // a cause on both sides needs a sign on both sides (or a midline one)
   const whole=h.side!=='M'||(sided.has('L')&&sided.has('R'))||(h.own&&fits.some(k=>h.own.test(k)));
   return {...h,fits,left,against,spared,coreHit:core,size:Object.keys(h.can).length,ok:whole&&(!h.need||h.need(fits))&&(fits.some(k=>!k.endsWith('|M'))||(h.own&&fits.some(k=>h.own.test(k))))}})
  .filter(h=>h.ok).sort((a,b)=>a.left.length-b.left.length||a.against.length-b.against.length||a.spared.length-b.spared.length||b.coreHit-a.coreHit||a.size-b.size)}
// the unanswered test that divides the leading causes best
function nextTest(E,marks,list){
 const top=list.length?list.filter(h=>h.left.length===list[0].left.length&&h.against.length===list[0].against.length).slice(0,8):[];
 // a stroke must not wait for the other tests
 if(!marks['sudden|M']&&top.some(h=>h.kind==='brain'||h.kind==='deep'))return {key:'sudden|M',yes:top.filter(h=>h.can['sudden|M']).map(h=>h.id),no:top.filter(h=>!h.can['sudden|M']).map(h=>h.id)};
 const lead=top.length>1?top:list.slice(0,4);if(lead.length<2)return null;
 let best=null;const keys=new Set(lead.flatMap(h=>Object.keys(h.can)));
 for(const k of keys){if(marks[k]||k.startsWith('eeg'))continue;const sure=lead.filter(h=>h.core.includes(k)),may=lead.filter(h=>h.can[k]&&!h.core.includes(k)),no=lead.filter(h=>!h.can[k]);
  const opposite=lead.some(h=>h.can[k]?.includes('low'))&&lead.some(h=>h.can[k]?.includes('high')),v=3*Math.min(sure.length,no.length)+Math.min(sure.length+may.length,no.length)+(opposite?2:0)+(lead[0].can[k]?.5:0);
  if(v>0&&(!best||v>best.v))best={key:k,v,yes:(sure.length?sure:may).map(h=>h.id),no:no.map(h=>h.id)}}
 return best}
function urgent(marks){
 const y=k=>marks[k+'|M']==='bad',on=(k,s)=>!!marks[k+'|'+s]&&marks[k+'|'+s]!=='ok',any=(...a)=>a.some(k=>on(k,'L')||on(k,'R')),two=(...a)=>['L','R'].every(s=>a.some(k=>on(k,s))),low=(...a)=>['L','R'].every(s=>a.some(k=>marks[k+'|'+s]==='low')),out=[],say=t=>{if(!out.includes(t))out.push(t)},now=!y('old');
 // `now` is off only when the illness is old and nothing is new; what may kill within hours never looks at it
 // everything a person can lose at once; knocking and stretching tests, reflexes and the EEG are not a loss
 const loss=Object.keys(marks).some(k=>marks[k]==='bad'&&!k.endsWith('|M')&&!/^(tinel|spurling|slr|face_pain|eeg)/.test(k)),grows=y('rising')||y('breath'),tired=y('fatigue');
 if(grows)say('Нарастающая слабость или трудное дыхание: нужна срочная помощь, может отказать дыхание.');
 if(tired&&(y('breath')||(now&&y('speech'))))say('Слабость с нарушением дыхания, глотания или речи при быстрой утомляемости: возможен миастенический криз, нужна срочная помощь.');
 if(now&&!grows&&((two('knee_ext','hip_flex')&&low('r_knee','r_ankle'))||(two('sh_abd','elb_flex','elb_ext')&&low('r_biceps','r_triceps','r_radius'))))say('Слабость с двух сторон и снижены рефлексы: если это началось за дни или недели, может отказать дыхание. Нужен срочный осмотр.');
 if(y('passed'))say('Было и прошло: возможен предвестник инсульта. Вызывайте скорую сразу, даже если сейчас всё в порядке.');
 const face=['L','R'].some(s=>on('smile',s)&&['fing_ext','fing_abd','wrist_ext','elb_ext','sh_abd'].some(k=>on(k,s)))&&!two('smile');
 if(y('vertigo')||(now&&((y('sudden')&&(loss||y('speech')||y('diplopia')||y('closed')))||(y('speech')&&!tired&&!y('fasc')&&!grows)||(face&&!grows))))say('Возможен инсульт: вызывайте скорую, не дожидаясь остальных проб.');
 if(y('headache'))say('Внезапная самая сильная головная боль: возможно кровоизлияние, вызывайте скорую.');
 if(['L','R'].some(s=>on('ptosis',s)&&!on('ptosis',s==='L'?'R':'L')&&(on('pupil',s)||y('headache')||(y('diplopia')&&!tired))))say('Опущенное веко с одной стороны и двоение или широкий зрачок: пока не исключена аневризма, нужна срочная помощь.');
 if(y('cold'))say('Конечность холодная, без пульса или распирает от боли: вызывайте скорую, её можно потерять за часы.');
 if(y('saddle'))say('Онемение промежности или нарушение мочеиспускания: возможно сдавление спинного мозга или корешков конского хвоста. Нужны срочная помощь и МРТ всего позвоночника.');
 else if(now&&two('slr')&&(any('foot_up','foot_down','toe_up','knee_ext')||low('r_ankle')))say('Боль от поясницы в обе ноги и слабость: срочно исключить сдавление корешков конского хвоста, спросить о мочеиспускании.');
 if(now&&y('seizure'))say('Приступ первый в жизни, дольше 5 минут или повторный без возвращения сознания: вызывайте скорую.');
 if(!now);
 else if(two('babinski','clonus')||y('level')||(two('foot_up','knee_ext','hip_flex','foot_down')&&any('babinski','clonus')))say('Слабы обе ноги и есть признаки поражения спинного мозга: нужен срочный осмотр.');
 else if(['L','R'].some(s=>on('pain_leg',s==='L'?'R':'L')&&!on('pain_leg',s)&&['foot_up','knee_ext','hip_flex','foot_down','babinski'].some(k=>on(k,s))))say('С одной стороны слабость, с другой не чувствуется боль: возможно поражение половины спинного мозга, нужен срочный осмотр.');
 if(now&&y('diplopia')&&low('r_ankle','r_knee'))say('Двоение и пропавшие рефлексы с двух сторон: возможен синдром Гийена-Барре, нужна срочная помощь, может отказать дыхание.');
 if(now&&any('horner'))say('Узкий зрачок и опущенное веко, если это появилось недавно, особенно с болью в шее или у глаза: срочно исключить расслоение сонной артерии.');
 return out}
// what to write when «old, nothing new» took a warning away: the page never falls silent without saying so
function quiet(marks){if(marks['old|M']!=='bad')return '';const m={...marks};delete m['old|M'];return urgent(m).length>urgent(marks).length?'Отмечено «давно, ничего нового», поэтому часть срочных предупреждений не показана. Если что-то появилось или стало хуже за последние часы, дни или недели, снимите эту отметку: тогда это срочно.':''}
if(typeof module!=='undefined')module.exports={quiet,hypotheses,rank,nextTest,urgent};
