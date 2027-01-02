// One line from the muscle to the brain (increment 226). Pure functions, tested in node. It reads no new signs: it only places
// what the other sections have read on the way of one arm or leg, and looks where the abnormal parts meet.
// s: {marks, enmg, eeg, line:{since, "tms|hand|R":"central"}}; w: the answer of wholeRead; limb: 'hand'|'leg'; side: 'L'|'R' of the body
const LUP=['muscle','junction','nerve','plexus','root','cord','stem','brain'],LOT=s=>s==='L'?'R':'L',LNERVE={hand:['median','ulnar','radial'],leg:['fibular','tibial','sural']};
// where a named place lies on this line; null: it is not on the line
function lineStations(E,p,limb,side){const [r,s]=p.id.replace(/^eeg:/,'eeg_').split('|'),same=!s||s==='M'||s===side,cross=!s||s==='M'||s===LOT(side);
 if(p.id==='acute')return ['nerve','plexus','root'];if(p.id==='proximal')return ['plexus','root'];if(p.id==='motor')return ['muscle','junction','root','cord'];if(r==='longway')return limb==='leg'&&same?['root','cord','stem','brain']:null;if(r==='brainway')return limb==='hand'&&same?['cord','stem','brain']:null;
 if(r==='S1'&&limb==='leg'&&same)return ['root'];
 if(r.startsWith('eeg_')){const a=r.slice(4);return a==='diffuse'?null:cross&&['central','frontal','parietal'].includes(a)?['brain']:null}
 if(p.kind==='nerve'){const part=new Set(Object.values(E.tests).filter(t=>t.nerves.includes(r)).map(t=>t.part));return same&&part.has(limb)?['nerve']:null}
 if(p.kind==='root'){if(r==='roots')return ['root'];return same&&(/^[CT]/.test(r)?'hand':'leg')===limb?['root']:null}
 if(p.kind==='plexus')return same&&(/leg/.test(r)?'leg':'hand')===limb?['plexus']:null;
 if(p.kind==='cauda')return limb==='leg'?['root']:null;
 if(p.kind==='brain'){if(r==='cerebellum'||r==='brain_vision'||r==='brain_face')return null;if(r==='brain_hand'&&limb!=='hand'||r==='brain_leg'&&limb!=='leg')return null;return cross?['brain']:null}
 return {poly:['nerve'],cord:['cord'],neuron:['cord'],stem:['stem'],muscle:['muscle'],junction:['junction']}[p.kind]||null}
function lineRead(D,B,s,w,limb,side,F){
 if(limb==='eye'||limb==='ear')return senseRead(D,B,s,w,limb,side,F);
 const E=B.exam,m=s.marks||{},v=s.enmg||{},g=s.eeg||{},x=s.line||{},rows=[],seen=x=>x!==undefined&&x!==''&&x!==null,num=x=>seen(x)&&!isNaN(+x)?+x:null,N=LNERVE[limb],kid=num(v.age)!==null&&+v.age<18;
 const put=(k,o)=>{const r={k,ok:[],bad:[],state:'ok',text:'',...o};if(kid&&['sens','motor','late','needle','rns'].includes(k))Object.assign(r,{ok:[],bad:[],state:'unsure',text:'нормы только для взрослых'});else r.state=o.state||(r.bad.length?'bad':'ok');rows.push(r)},up=(a,b)=>LUP.slice(LUP.indexOf(a),LUP.indexOf(b)+1);
 // examination: every place it still allows, if the place lies on this line
 if(w.tests.exam?.state==='bad'){const l=w.places.filter(p=>p.by.includes('exam')).map(p=>[p,lineStations(E,p,limb,side)]).filter(q=>q[1]);if(l.length)put('exam',{bad:LUP.filter(k=>l.some(q=>q[1].includes(k))),text:l.length===1?l[0][0].name:`подходит мест: ${l.length}`})}
 // conduction: only the numbers of this arm or leg
 const r=Object.keys(v).length?F.enmgRead(B.enmg,E,v,s.norm||'preston',s.own):{cells:{},sheath:{},block:{}},cell=(n,q)=>r.cells[`${n}.${q}|${side}`],pick=l=>N.flatMap(n=>l.map(q=>[n,q,cell(n,q)])).filter(q=>q[2]&&q[2].state!=='alone'),nm=l=>[...new Set(l.map(q=>B.enmg.nerves[q[0]].toLowerCase()))].join(', '),bad=l=>l.filter(q=>q[2].state==='bad'),skip=l=>l.some(q=>q[2].state==='skip');
 const se=pick(['samp','scv','slat','ring','palm']),sb=bad(se),old=+v.age>=70&&sb.length&&sb.every(q=>q[0]==='sural');
 if(se.length){if(old)put('sens',{state:'unsure',text:'после 70 лет икроножный ответ бывает слабым и у здоровых'});else if(sb.length)put('sens',{bad:sb.some(q=>q[1]==='samp')?['nerve','plexus']:['nerve'],text:'отклонение: '+nm(sb)});else if(skip(se))put('sens',{state:'unsure',text:'часть чисел не учтена'});else put('sens',{ok:['nerve','plexus'],text:'норма: '+nm(se)})}
 const mo=pick(['amp','ampp','ampe','dml','cv','cve','dur','durp']),mb=bad(mo),slow=mb.filter(q=>q[1]!=='amp');
 if(mo.length){if(mb.length)put('motor',{bad:slow.length?['nerve']:up('muscle','cord'),text:(slow.length?'отклонение: ':'слабый ответ: ')+nm(mb)});else if(skip(mo))put('motor',{state:'unsure',text:'часть чисел не учтена'});else put('motor',{ok:['nerve'],text:'норма: '+nm(mo)})}
 const fw=pick(['f']),fb=bad(fw),h=limb==='leg'?num(v['h|'+side]):null,hb=h!==null&&(h===0||h>B.enmg.h);
 if(fw.length||h!==null){const near=fb.some(q=>mb.some(z=>z[0]===q[0]));if(fb.length||hb)put('late',{bad:near||!fb.length?['nerve','plexus','root']:['plexus','root'],text:fb.length?'поздние или нет: '+nm(fb):'H-рефлекс поздний или нет'});else if(skip(fw))put('late',{state:'unsure',text:'часть чисел не учтена'});else put('late',{ok:['nerve','plexus','root'],text:'норма'})}
 // needle
 const part=k=>Object.values(E.tests).find(t=>t.kind==='power'&&t.spot===k)?.part,nd=Object.entries(v).filter(([k,q])=>k.startsWith('needle.')&&q&&k.endsWith('|'+side)&&part(k.slice(7,-2))===limb).map(([k,q])=>q);
 if(nd.length){const neu=nd.includes('neuro'),myo=nd.some(q=>q==='myo'||q==='myot'),fresh=nd.includes('fresh');if(neu&&myo)put('needle',{state:'unsure',text:'в одних мышцах картина нерва, в других самой мышцы'});else if(myo)put('needle',{bad:['muscle'],text:'страдает мышца'});else if(neu)put('needle',{bad:up('nerve','cord'),text:'страдает нерв, корешок или двигательная клетка'});else if(fresh)put('needle',{bad:['muscle',...up('nerve','cord')],text:'разряды в покое'});else if(nd.includes('fasc'))put('needle',{state:'unsure',text:'только подёргивания'});else put('needle',{ok:['muscle',...up('nerve','cord')],text:`норма, мышц: ${nd.length}`})}
 const rn=Object.keys(B.enmg.rns).map(k=>num(v['rns.'+k])).filter(q=>q!==null),ef=num(v.effort);
 if(rn.length||ef!==null){const b=rn.some(q=>q>=10)||ef!==null&&ef>=60;put('rns',b?{bad:['junction'],text:'передача нарушена'}:{ok:['junction'],text:'норма'})}
 const sp=v[(limb==='hand'?'ssep_hand|':'ssep_leg|')+side];
 if(sp)put('ssep',sp==='ok'?{ok:up('nerve','brain'),text:'норма'}:sp==='arm'?{bad:['nerve','plexus'],text:'задержка до ключицы'}:sp==='neck'?{ok:['nerve','plexus'],bad:['root','cord'],text:'задержка в шее'}:sp==='brain'?{ok:['nerve','plexus','root'],bad:['cord','stem','brain'],text:'задержка от шеи до коры'}:{bad:up('nerve','brain'),text:'поздний или нет, участок не виден'});
 const t=x[`tms|${limb}|${side}`];if(t)put('tms',t==='ok'?{ok:up('nerve','brain'),text:'норма'}:t==='central'?{ok:['nerve','plexus','root'],bad:['cord','stem','brain'],text:'задержка от коры до позвоночника'}:{ok:['cord','stem','brain'],bad:['nerve','plexus','root'],text:'задержка от позвоночника до мышцы'});
 // EEG: the cortex of the other side, and only the part that serves this limb
 if(g.kind==='ok')put('eeg',{ok:['brain'],text:'норма'});else if(g.kind==='diffuse')put('eeg',{state:'unsure',text:'замедление по всей голове, без стороны'});else if(g.kind&&g.area&&g.side){const near=['central','frontal','parietal'].includes(g.area),part=limb==='hand'?'руки':'ноги';if(near&&g.side===LOT(side))put('eeg',{bad:['brain'],text:w.tests.eeg.text});else put('eeg',{state:'unsure',text:`${w.tests.eeg.text}: это не зона этой ${part}`})}
 const red=rows.filter(q=>q.bad.length),hard=red.filter(q=>q.k!=='exam'),ex=red.find(q=>q.k==='exam'),inst=hard.length?LUP.filter(k=>hard.every(q=>q.bad.includes(k))):[];
 // the measurement decides, the examination only narrows it (increment 227)
 const both=ex&&inst.length?inst.filter(k=>ex.bad.includes(k)):[],alone=!!ex&&!hard.length,clash=ex&&inst.length&&!both.length?ex.bad:null,meet=alone?ex.bad:hard.length&&!inst.length?null:both.length?both:inst;
 // pairs
 const pairs=[],by=k=>rows.find(q=>q.k===k),of=(k,n)=>E.tests[k]&&E.tests[k].nerves.includes(n),ill=f=>Object.entries(m).filter(([k,q])=>q==='bad'&&k.endsWith('|'+side)&&f(E.tests[k.split('|')[0]])).map(([k])=>k.split('|')[0]);
 const numb=ill(t=>t&&t.part===limb&&t.kind==='sense'),fine=se.filter(q=>q[1]==='samp'&&q[2].state==='ok').map(q=>q[0]),weak=ill(t=>t&&t.part===limb&&t.kind==='power');
 if(by('sens')?.state==='ok'&&numb.some(k=>fine.some(n=>of(k,n))))pairs.push('above');
 if(weak.length&&by('needle')?.state==='ok'&&by('motor')?.state==='ok'&&by('rns')?.state!=='bad')pairs.push('central');
 if(by('motor')?.state==='bad'&&!slow.length&&by('sens')?.state==='ok')pairs.push('low');
 if(by('eeg')?.state==='ok'&&meet&&meet.includes('brain'))pairs.push('deep');
 if(by('ssep')?.state==='ok'&&m[(limb==='hand'?'pain_arm|':'pain_leg|')+side]==='bad')pairs.push('pain');
 if(g.kind==='diffuse'&&rows.some(q=>['sens','motor','late','needle','rns'].includes(q.k)&&q.bad.length))pairs.push('diffuse');
 // too early?
 const early=[],soon=k=>D.time[k].early.includes(x.since);if(x.since){if(soon('nerves')&&['sens','motor'].some(k=>by(k)?.state==='ok'))early.push('nerves');if(soon('needle')&&by('needle')?.state==='ok')early.push('needle');if(soon('fresh')&&nd.includes('fresh'))early.push('fresh');if(soon('acute')&&w.places.some(p=>p.id==='acute')&&['sens','motor','late'].some(k=>by(k)?.state==='ok'))early.push('acute');if(soon('eeg')&&by('eeg')?.state==='ok'&&m['seizure|M']==='bad')early.push('eeg')}
 const could=meet&&meet.length&&meet.length<LUP.length?Object.keys(D.studies).filter(k=>k!=='exam'&&!by(k)&&meet.some(q=>D.studies[k].sees.includes(q))):[];
 // numbers beyond the limit that could not be counted: never to be read as «nothing found» (increment 233)
 const lone=N.flatMap(n=>Object.keys(r.cells).filter(k=>k.startsWith(n+'.')&&k.endsWith('|'+side)&&r.cells[k].state==='alone')),left=[...se,...mo,...fw].filter(z=>z[2].state==='skip');
 const open=[...rows.filter(q=>q.state==='unsure'&&q.k!=='eeg').map(q=>q.k),...(lone.length?['lone']:[])],why=!open.length?[]:[...(kid?['kid']:new Set(left.flatMap(z=>[z[2].why,...(z[2].also?['dist']:[])]))),...(lone.length?['lone']:[]),...(nd.length&&by('needle').state==='unsure'&&!kid?['needle']:[]),...(old?['old']:[])];
 return {limb,side,rows,red:red.length,meet,clash,alone,pairs,early,could,open,why}}
// sight and hearing: every investigation answers for its own part, the place is taken from what the other sections have read
function senseRead(D,B,s,w,limb,side,F){
 const rows=[],m=s.marks||{},g=s.eeg||{},order=D.sets[limb],put=(k,o)=>{const r={k,ok:[],bad:[],text:'',...o};r.state=o.state||(r.bad.length?'bad':'ok');rows.push(r)},sd={L:'слева',R:'справа'};
 if(limb==='eye'){const half=w.places.some(p=>p.by.includes('exam')&&/^(brain_vision|brain_space|hemisphere)/.test(p.id))&&['L','R'].some(x=>m['field|'+x]==='bad');if(half)put('exam',{bad:['tract','vcortex'],text:'выпала половина поля зрения: это бывает позади перекрёста, в обоих глазах сразу'});
  const v=(s.enmg||{})['vep|'+side];if(v)put('vep',v==='late'?{bad:['eye','optic'],text:'поздний или нет: сначала проверяют сам глаз'}:{ok:['eye','optic'],text:'норма'});
  if(g.kind==='ok')put('eeg',{ok:['vcortex'],text:'норма'});else if(g.area==='occipital'&&g.side&&['slow','spike','seizure'].includes(g.kind))put('eeg',{bad:['vcortex'],text:w.tests.eeg.text})}
 else{const st=w.places.filter(p=>p.by.includes('exam')&&(p.id==='brainstem|'+side||p.id==='stem_both'));if(st.length)put('exam',{bad:['lower','upper'],text:st[0].name});
  const e=s.ear||{};if(Object.entries(e).some(([k,x])=>k.endsWith('|'+side)&&x!==''&&x!==undefined)){const r=F.earRead(B.ear,e),p=r.places.find(p=>p.id.endsWith('|'+side)),at={nerve:['n8','lower'],upper:['upper'],both:['lower','upper'],ear:['ear'],silent:['ear','n8'],unclear:['ear','n8','lower','upper']};
   if(p)put('baep',{bad:at[p.text],text:p.name});else if(r.enough&&r.normal)put('baep',{ok:order,text:'норма'});else if(r.enough&&r.places.length)put('baep',{state:'unsure',text:`отклонение с другой стороны, ${sd[side]} не названо`});else put('baep',{state:'unsure',text:'вывода нет'})}}
 const red=rows.filter(q=>q.bad.length),hard=red.filter(q=>q.k!=='exam'),ex=red.find(q=>q.k==='exam'),inst=hard.length?order.filter(k=>hard.every(q=>q.bad.includes(k))):[],both=ex?inst.filter(k=>ex.bad.includes(k)):[],alone=!!ex&&!hard.length,clash=ex&&inst.length&&!both.length?ex.bad:null,meet=alone?ex.bad:hard.length&&!inst.length?null:both.length?both:inst,by=k=>rows.find(q=>q.k===k);
 const pairs=limb==='eye'&&ex&&by('vep')?.state==='ok'?['field']:[],could=meet&&meet.length?Object.keys(D.studies).filter(k=>k!=='exam'&&!by(k)&&meet.some(q=>D.studies[k].sees.includes(q))):[];
 return {limb,side,rows,red:red.length,meet,clash,alone,pairs,early:[],could,open:[],why:[]}}
// the arm or the leg the page opens on: where most investigations are abnormal, then where the examination has most marks
function lineStart(D,B,s,w,F){const m=s.marks||{},ill=(l,x)=>Object.entries(m).filter(([k,v])=>v!=='ok'&&k.endsWith('|'+x)&&B.exam.tests[k.split('|')[0]]?.part===l).length,score=([l,x])=>{const r=lineRead(D,B,s,w,l,x,F);return r.red*100+r.open.length*50+ill(l,x)};
 return [['hand','R'],['hand','L'],['leg','R'],['leg','L'],['eye','R'],['eye','L'],['ear','R'],['ear','L']].map(a=>[a,score(a)]).reduce((a,b)=>b[1]>a[1]?b:a)[0]}
if(typeof module!=='undefined')module.exports={lineRead,lineStations,lineStart};
