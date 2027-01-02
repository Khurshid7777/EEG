// Everything about one person together (increment 207). Pure function, tested in node.
// s: {marks, enmg, ear, eeg:{kind,area,side}}; F: the reading functions of the other panels
const WSD={L:'слева',R:'справа'};
// the class of a place: which investigations can see it at all
function wholeClass(id,kind){const r=id.split('|')[0];if(r==='junction')return 'junction';if(r==='oculomotor')return 'third';if(r==='release')return 'junction';if(r==='neuron'||r==='motor')return 'neuron';if(r==='stem_both'||r==='brainstem'||r==='brainway')return 'stem';if(r==='optic')return 'eye';if(r==='myotonia')return 'muscle';
 return {brain:'brain',deep:'brain',cord:'cord',root:'root',plexus:'plexus',nerve:'nerve',poly:'poly',cauda:'cauda',muscle:'muscle'}[kind]||null}
function wholeRead(D,B,s,F){
 const marks=s.marks||{},E=B.exam,tests={},places=[],urgent=[],n=x=>x!==undefined&&x!==''&&x!==null,set=(k,state,text)=>{tests[k]={state,text}};
 const put=(id,name,kind,by,refs,sure)=>{const hit=places.find(p=>p.id===id||(refs||[]).includes(p.id)||p.refs.includes(id));if(hit){if(!hit.by.includes(by))hit.by.push(by);return hit}const p={id,name,kind,by:[by],refs:refs||[],sure};places.push(p);return p};
 // examination: the places that explain it equally well, the most fitting first
 const filled=Object.keys(marks).filter(k=>marks[k]&&!k.startsWith('eeg|')),found=filled.filter(k=>marks[k]!=='ok');let tie=0;
 if(filled.length){const own=Object.fromEntries(Object.entries(marks).filter(([k])=>!k.startsWith('eeg|'))),r=F.rank(E,own),w=h=>h.left.length*100+h.against.length*10+Math.min(9,h.spared.length),only=found.length&&found.every(k=>k==='seizure|M');
  const top=only?[]:r.filter(h=>w(h)===w(r[0]));tie=top.length;for(const h of (r.length&&!only?r.filter(h=>h.left.length===r[0].left.length&&h.against.length===r[0].against.length).slice(0,6):[]))places.push({id:h.id,name:h.name+(h.where?' '+h.where:''),kind:wholeClass(h.id,h.kind),by:['exam'],refs:[],sure:top.length===1,weak:!top.includes(h)});
  set('exam',found.length?'bad':'ok',found.length?`отклонений ${found.length}`:'отклонений не отмечено');urgent.push(...F.urgent(own))}
 // EEG, as the physician's conclusion says it
 const g=s.eeg||{};if(g.kind){if(g.kind==='ok')set('eeg','ok','норма');else if(g.kind==='diffuse'){set('eeg','bad','замедление по всей голове');put('eeg:diffuse','Мозг целиком: замедление по всей голове','brain','eeg')}
  else if(!g.area||!g.side)set('eeg','unsure','укажите, где и с какой стороны');
  else{const a=D.eeg.area.find(x=>x[0]===g.area)[1],w={slow:'замедление',spike:'разряды',seizure:'приступ'}[g.kind];set('eeg','bad',`${w}: ${a} ${WSD[g.side]}`);const under=D.under[g.area].map(x=>x+'|'+g.side),hit=places.filter(p=>under.includes(p.id));if(hit.length)for(const p of hit)p.by.push('eeg');else put(`eeg:${g.area}|${g.side}`,`Кора: ${a} ${WSD[g.side]}`,'brain','eeg')}
  if(g.kind==='seizure')urgent.push('Приступ на записи: если он длится дольше 5 минут или человек не приходит в себя, вызывайте скорую.')}
 // nerves and muscles
 const v=s.enmg||{},has=f=>Object.entries(v).some(([k,x])=>n(x)&&f(k));if(Object.keys(v).length){const r=F.enmgRead(B.enmg,E,v,s.norm||'preston',s.own);urgent.push(...r.urgent);const test=t=>['root','roots','plexleg','nerve','neuron','muscle','myotonia'].includes(t)?'needle':['junction','release'].includes(t)?'rns':['optic','cord','brainway','plexus','longway'].includes(t)?'ep':['blink_in','blink_out','pons'].includes(t)?'ep':'nerves';
  const kinds={median:'nerve',ulnar:'nerve',fibular:'nerve',fibre:'nerve',poly:'poly',sheath:'poly',sparing:'poly',motor:'neuron',proximal:'root',root:'root',nerve:'nerve',neuron:'neuron',muscle:'muscle',myotonia:'muscle',junction:'junction',release:'junction',optic:'eye',cord:'cord',brainway:'stem',plexus:'plexus',plexleg:'plexus',roots:'root',acute:'poly',multi:'poly',longway:'cord',blink_in:'nerve',blink_out:'nerve',pons:'stem'},seen=new Set();
  for(const p of r.places){const by=p.text==='root'&&p.id.startsWith('S1')&&!has(k=>k.startsWith('needle.'))?'nerves':test(p.text);seen.add(by);const hits=places.filter(q=>q.by.includes('exam')&&(q.id===p.id||p.refs.includes(q.id)));if(hits.length)for(const q of hits){if(!q.by.includes(by))q.by.push(by)}else put(p.id,p.name,kinds[p.text],by,p.refs,p.sure)}
  const young=n(v.age)&&+v.age<18,part=(k,f)=>{if(!has(f))return;if(young){set(k,'unsure','нормы только для взрослых');return}if(seen.has(k))set(k,'bad','есть отклонения');else if(k==='nerves')r.skipped||!r.enough||Object.values(r.cells).some(c=>c.state==='bad'||c.state==='alone')?set(k,Object.values(r.cells).some(c=>c.state==='bad')?'bad':'unsure',Object.values(r.cells).some(c=>c.state==='bad')?'есть отклонения':'вывода нет'):set(k,'ok','в норме');
   else if(k==='needle')set(k,Object.entries(v).some(([q,x])=>q.startsWith('needle.')&&x&&x!=='ok')?'bad':'ok',Object.entries(v).some(([q,x])=>q.startsWith('needle.')&&x&&x!=='ok')?'есть отклонения':'в норме');else set(k,'ok','в норме')};
  // a late answer that names no place is still late (increment 234)
  const odd=(k,f)=>{if(!young&&tests[k]?.state==='ok'&&Object.entries(v).some(([q,x])=>n(x)&&f(q,x)))set(k,'bad','есть отклонения')},G=B.enmg;
  part('nerves',k=>/^(median|ulnar|fibular|tibial|sural|radial)\.|^h\|/.test(k));part('needle',k=>k.startsWith('needle.'));part('rns',k=>k.startsWith('rns.')||k==='effort');part('ep',k=>/^(vep|ssep|blink)/.test(k));
  odd('nerves',(q,x)=>q.startsWith('h|')&&(+x===0||+x>G.h));odd('ep',(q,x)=>q.startsWith('blink.')?+x===0||+x>G.blink[q.slice(6,-2)][1]:/^(vep|ssep)/.test(q)&&x!=='ok')}
 // hearing
 if(s.ear&&Object.entries(s.ear).some(([k,x])=>k.includes('|')&&n(x))||s.ear?.sudden==='yes'){const r=F.earRead(B.ear,s.ear);urgent.push(...r.urgent);if(r.enough)set('ear',r.places.length?'bad':r.normal?'ok':'unsure',r.places.length?'есть отклонения':r.normal?'в норме':'вывода нет');
  for(const p of r.places){const hits=places.filter(q=>q.by.includes('exam')&&p.refs.includes(q.id));if(hits.length)for(const q of hits)q.by.push('ear');else put('ear:'+p.id,p.name,['ear','silent'].includes(p.text)?'ear':'stem','ear',p.refs,p.sure)}}
 // pulse, pressure, sweat
 if(s.veg&&Object.keys(s.veg).length){const r=F.autoRead(B.veg,s.veg);urgent.push(...r.urgent);if(r.enough)set('veg',r.places.length?'bad':r.normal?'ok':'unsure',r.places.length?'есть отклонения':r.normal?'в норме':'вывода нет');
  for(const p of r.places){if(p.id!=='wide'&&r.places[0].id==='wide')continue;const hits=places.filter(q=>q.by.includes('exam')&&p.refs.includes(q.id));if(hits.length)for(const q of hits){if(!q.by.includes('veg'))q.by.push('veg')}else put('veg:'+p.id,p.name,['fluid','drop','race'].includes(p.id)?'flow':'auto','veg',p.refs,p.sure)}}
 // when another investigation has chosen among equal places of the examination, the others step back
 const chosen=places.filter(p=>p.by.includes('exam')&&p.by.length>1);let list=places.filter(p=>chosen.length?!(p.by.length===1&&p.by[0]==='exam'):!(p.weak&&p.by.length===1));
 list.sort((a,b)=>b.by.length-a.by.length||(b.by.includes('exam')-a.by.includes('exam')));
 for(const p of list){p.against=[];p.open=[];p.blind=[];for(const k in tests)if(tests[k].state==='ok'&&k!=='exam'){const c=['acute','small'].includes(p.id)&&k==='nerves'?1:(D.sees[k]||{})[p.kind]||0;p[c===2?'against':c===1?'open':'blind'].push(k)}else if(k==='exam'&&tests[k].state==='ok')p.open.push(k)}
 for(const p of list)if(p.id==='acute'&&p.open.includes('nerves'))p.note='В первые дни проведение по нервам часто ещё в норме.';
 for(const p of list)if(p.id==='small'&&p.open.includes('nerves'))p.note='Тонкие волокна обычная ЭНМГ не видит, поэтому норма здесь ожидаема.';
 // two groups that no investigation joins
 const lead=list[0],alone=lead?list.filter(p=>p!==lead&&!p.by.some(k=>lead.by.includes(k))):[];
 const next=[],done=Object.keys(tests);if(lead)for(const x of D.next[lead.kind]||[]){if(D.tests[x]){if(!tests[x]||tests[x].state==='unsure')next.push(D.tests[x])}else next.push(x)}
 if(lead&&!tests.exam)next.unshift(D.tests.exam);
 const calm=!list.length&&done.length&&Object.values(tests).every(t=>t.state==='ok')?'Во всём, что сделано, отклонений нет. Это не значит, что человек здоров: часть болезней эти исследования не видят, например тонкие волокна, раннюю стадию или боль.':'';
 return {tests,places:list,urgent:[...new Set(urgent)],apart:alone.length>0,next,done,calm,tie}}
if(typeof module!=='undefined')module.exports={wholeRead,wholeClass};
