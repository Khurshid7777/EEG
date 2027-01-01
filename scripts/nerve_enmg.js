// Reading a table of nerve conduction, needle EMG, repetitive stimulation and evoked potentials (increment 201). Pure functions, tested in node.
// v: {"median.dml|R": 5.4, "needle.biceps|L": "neuro", "rns.hand": 12, "vep|R": "late", "temp_hand": 33, "dist": "yes", "age": 45, "rising": "yes"}; 0 means "no response"
const ENS={L:'слева',R:'справа'},enNum=x=>x===''||x===undefined||x===null||isNaN(+x)?null:+x;
function enmgRead(D,E,v,set,own){
 const lim={...D.norms[set==='own'?'preston':set].lim,...(set==='own'?own||{}:{})},get=(k,s)=>enNum(v[k+'|'+s]),cells={},notes=[],places=[],urgent=[],age=enNum(v.age),arm=n=>n==='median'||n==='ulnar';
 const th=enNum(v.temp_hand),tf=enNum(v.temp_foot),warm=n=>arm(n)?th!==null&&th>=32:tf!==null&&tf>=31,dist=v.dist==='yes';
 for(const n in D.rows)for(const m of D.rows[n])for(const s of 'LR'){const x=get(n+'.'+m,s);if(x===null)continue;const l=lim[n+'.'+m],dir=D.measures[m][2],c={v:x,lim:l,dir,state:'ok'};
  if(dir){c.state=(m==='f'&&x===0)||(dir==='low'?x<l:x>l)?'bad':'ok';const speed=!['amp','samp','ring','palm'].includes(m);if(c.state==='bad'&&speed&&!warm(n)){c.state='skip';c.why='cold';c.also=['dml','slat'].includes(m)&&!dist}else if(c.state==='bad'&&['dml','slat','ring','palm'].includes(m)&&!dist){c.state='skip';c.why='dist'}}
  cells[`${n}.${m}|${s}`]=c}
 const st=(n,m,s)=>cells[`${n}.${m}|${s}`]?.state,bad=(n,m,s)=>st(n,m,s)==='bad',val=(n,m,s)=>cells[`${n}.${m}|${s}`]?.v??null;
 // a drop at the elbow or the knee is judged against the same nerve below it
 const local={};for(const n of ['ulnar','fibular'])for(const s of 'LR'){const a=val(n,'cv',s),b=val(n,'cve',s),p=val(n,'ampp',s),q=val(n,'ampe',s),slow=warm(n)&&a!==null&&b!==null&&a-b>10&&(n==='fibular'||b<50),drop=p!==null&&q!==null&&p>0&&q/p<.8;
  if(b!==null&&slow)cells[`${n}.cve|${s}`].state='bad';if(q!==null&&drop)cells[`${n}.ampe|${s}`].state='bad';local[n+'|'+s]=+slow+ +drop}
 // damaged sheath: far beyond what a loss of fibres can give
 const sheath={},block={};for(const n of ['median','ulnar','fibular','tibial'])for(const s of 'LR'){const a=val(n,'amp',s),p=val(n,'ampp',s),c=val(n,'cv',s),d=val(n,'dml',s),f=val(n,'f',s),k=n+'|'+s,why=[];
  if(c!==null&&bad(n,'cv',s)&&c<=.7*lim[n+'.cv'])why.push('cv');if(d!==null&&bad(n,'dml',s)&&d>=1.5*lim[n+'.dml'])why.push('dml');if(f&&bad(n,'f',s)&&f>=(a!==null&&a<.8*lim[n+'.amp']?1.5:1.2)*lim[n+'.f'])why.push('f');
  if(n!=='tibial'&&a!==null&&p!==null&&a>=.2*lim[n+'.amp']&&p/a<=.7){block[k]=true;cells[`${n}.ampp|${s}`].state='bad';why.push('block')}
  const u=val(n,'dur',s),w=val(n,'durp',s);if(bad(n,'dur',s))why.push('dur');if(u&&w&&w/u>=(n==='tibial'?2:1.3)){cells[`${n}.durp|${s}`].state='bad';why.push('spread')}
  // pressed at the wrist or at the elbow, a nerve is late there for that reason alone
  const press=n==='median'&&bad(n,'dml',s)?['dml','f']:local[k]?['f']:[],real=why.filter(x=>!press.includes(x));if(real.length)sheath[k]=real}
 const nerves=new Set(Object.keys(cells).filter(k=>!/\.(ampp|ampe|cve|durp)\|/.test(k)).map(k=>k.split('.')[0]+k.slice(-2))),sens=Object.keys(cells).filter(k=>k.includes('.samp|')),motor=Object.keys(cells).filter(k=>k.includes('.amp|')),enough=nerves.size>=3&&sens.length>0&&motor.length>0;
 const add=(id,t,refs,sure,name)=>places.push({id,name:name||D.text[t][0]+(/\|[LR]$/.test(id)?' '+ENS[id.slice(-1)]:''),why:D.text[t][1],refs,sure,text:t}),kid=age!==null&&age<18,own1=(n,s)=>[...['amp'],'samp'].some(m=>bad(n,m,s));
 const sensOk=sens.length>=2&&sens.every(k=>cells[k].state==='ok');let motorLow=motor.filter(k=>cells[k].state==='bad').map(k=>k.replace('.amp','')),single=[];
 if(enough&&!kid){
  const many=Object.keys(sheath);if(many.length>=2)add('sheath','sheath',['poly','acute'],true);
  else{
   const poly=['L','R'].every(s=>bad('sural','samp',s)),spare=!poly&&['L','R'].some(s=>st('sural','samp',s)==='ok')&&!['L','R'].some(s=>bad('sural','samp',s))&&['median','ulnar'].every(n=>['L','R'].some(s=>bad(n,'samp',s)));if(spare)add('sparing','sparing',['acute'],false);if(poly)add('poly','poly',['poly','acute'],motorLow.some(k=>/fibular|tibial/.test(k)));
   for(const s of 'LR'){const wr=[bad('median','dml',s),bad('median','scv',s)||bad('median','slat',s),bad('median','ring',s),bad('median','palm',s),val('median','samp',s)===0],none=wr[4]||val('median','amp',s)===0;if(wr.some(x=>x)&&['dml','scv','slat'].some(m=>st('ulnar',m,s))&&!['dml','scv','slat','samp'].some(m=>bad('ulnar',m,s))){add('median|'+s,'median',['median|'+s],wr.filter(x=>x).length>1);places[places.length-1].grade=none?'тяжёлое':wr[0]?'среднее':wr[1]?'лёгкое':'минимальное'}
    for(const n of ['ulnar','fibular'])if(local[n+'|'+s])add(n+'|'+s,n,[n+'|'+s],local[n+'|'+s]>1)}
   const seen=new Set(places.map(p=>p.id));
   if(!poly&&!spare){single=[...new Set([...motorLow,...sens.filter(k=>cells[k].state==='bad').map(k=>k.replace('.samp',''))])].filter(k=>!seen.has(k));
    if(sensOk&&motorLow.length>=2){add('motor','motor',['neuron','muscle','C5|L','C6|L','C7|L','C8|L','T1|L','L4|L','L5|L','S1|L','C5|R','C6|R','C7|R','C8|R','T1|R','L4|R','L5|R','S1|R','cauda'],false);single=[]}
    for(const k of single){const [n,s]=k.split('|');add(k,'fibre',[k,...(n==='fibular'&&sensOk?['L5|'+s]:[]),...(n==='tibial'&&sensOk?['S1|'+s]:[])],false,`${D.nerves[n]} нерв ${ENS[s]}: страдают волокна`)}
    const late=['median','ulnar','fibular','tibial'].flatMap(n=>['L','R'].filter(s=>bad(n,'f',s)&&!['dml','cv','amp','ampp'].some(m=>bad(n,m,s))).map(s=>n+'|'+s));if(late.length&&!places.length)add('proximal','proximal',['acute','cauda','cord','C8|L','T1|L','L5|L','S1|L','C8|R','T1|R','L5|R','S1|R'],false)}}
  if(!['poly','sheath'].includes(places[0]?.id))for(const s of 'LR'){const h=get('h',s);const o=get('h',s==='L'?'R':'L');if(h!==null&&(h===0||h>D.h||(o&&h-o>1.5))&&st('sural','samp',s)==='ok'){if(o!==null&&o>0&&o<=D.h)add('S1|'+s,'root',['S1|'+s],false,'Корешок S1 '+ENS[s])}}}
 if(!kid){
  // needle: a muscle belongs to nerves and roots, as in the examination
  const T=Object.values(E.tests).filter(t=>t.kind==='power'&&t.spot),info=k=>{const l=T.filter(t=>t.spot===k);return {nerves:new Set(l.flatMap(t=>t.nerves)),roots:new Set(l.flatMap(t=>t.roots)),part:l[0]?.part}},nd=Object.entries(v).filter(([k,x])=>k.startsWith('needle.')&&x).map(([k,x])=>({k:k.slice(7,-2),s:k.slice(-1),x,...info(k.slice(7,-2))}));
  const real=nd.filter(m=>m.x==='neuro'),fresh=nd.filter(m=>m.x==='fresh'),myo=nd.filter(m=>m.x==='myo'),myot=nd.filter(m=>m.x==='myot'),own2=myo.length>=2&&!real.length,neu=own2?[]:[...real,...fresh];
  if(fresh.length)notes.push(own2?'Есть и разряды в покое: мышца поражена сейчас, например воспалением.':'Разряды в покое бывают и при болезни нерва, и при воспалении мышцы. Решают форма потенциалов и другие мышцы.');
  if(nd.some(m=>m.x==='fasc'))notes.push('Подёргивания без других изменений часто бывают у здоровых. Важны слабость, похудание мышц и другие находки иглы.');
  if(myot.length>=2)add('myotonia','myotonia',['muscle'],true);else if(myot.length)notes.push('Миотония в одной мышце: проверьте ещё одну.');
  if(own2)add('muscle','muscle',['muscle'],true);else if(myo.length)notes.push('Игла: '+(neu.length?'в одних мышцах картина нерва, в других самой мышцы. Одного места так не назвать.':'одной мышцы мало, проверьте ещё одну, лучше на плече и бедре.'));
  const wide=['L','R'].flatMap(s=>['hand','leg'].filter(p=>neu.some(m=>m.s===s&&m.part===p)).map(p=>p+s)),general=places.some(p=>['poly','sheath'].includes(p.id));
  if(neu.length&&!general){if(wide.some(x=>x.startsWith('hand'))&&wide.some(x=>x.startsWith('leg'))){if(sens.some(k=>cells[k].state==='bad'))notes.push('Игла находит повреждение и в руке, и в ноге, и чувствительные ответы тоже снижены: похоже на болезнь многих нервов.');else{const i=places.findIndex(p=>p.id==='motor');if(i>=0)places.splice(i,1);places.unshift({id:'neuron',name:D.text.neuron[0],why:D.text.neuron[1],refs:['neuron','cord'],sure:sensOk&&neu.length>=3&&real.length>0,text:'neuron'})}}
   else for(const s of 'LR'){const N=neu.filter(m=>m.s===s),O=nd.filter(m=>m.s===s&&m.x==='ok');if(N.length<2){if(N.length)notes.push(`Игла: одна мышца ${ENS[s]} место не укажет. Проверьте мышцу того же корешка, но другого нерва.`);continue}
    const cand=(f,t)=>[...new Set(N.flatMap(m=>[...m[f]]))].filter(x=>N.every(m=>m[f].has(x))).map(x=>({x,t,left:O.filter(m=>m[f].has(x)).length})),nl=cand('nerves','nerve'),past=nl.some(c=>D.nerves[c.x]&&bad(c.x,'samp',s)),all=[...nl,...(past?[]:cand('roots','root'))].sort((a,b)=>a.left-b.left),top=all.filter(c=>c.left===all[0].left).slice(0,3),found=[];
    for(const c of top)found.push({id:c.x+'|'+s,name:(c.t==='root'?'Корешок '+c.x:E.nerves[c.x]+(/нерв|ветвь/i.test(E.nerves[c.x])?'':' нерв'))+' '+ENS[s],why:D.text[c.t][1],refs:[c.x+'|'+s],sure:top.length===1&&O.length>0&&real.length>0,text:c.t});
    if(found.length){const ids=new Set(found.map(f=>f.id));for(let i=places.length-1;i>=0;i--)if(ids.has(places[i].id)||(['fibre','motor'].includes(places[i].text)&&places[i].refs.some(r=>ids.has(r))))places.splice(i,1);places.unshift(...found)}else notes.push(`Игла: мышцы ${ENS[s]} не укладываются в один нерв или корешок. Возможно сплетение или несколько корешков.`)}}
  const r=Object.keys(D.rns).map(k=>enNum(v['rns.'+k])).filter(x=>x!==null);if(r.some(x=>x>=10))add('junction','junction',['junction'],true);else if(r.length)notes.push('Частая стимуляция в норме миастению не исключает, особенно если страдают только глаза.');
  const inc=enNum(v.effort);if(inc!==null&&inc>=60){for(let i=places.length-1;i>=0;i--)if(['motor','junction','fibre'].includes(places[i].text))places.splice(i,1);add('release','release',['junction','muscle'],inc>=100&&motorLow.length>0)}
  const late=(k,s)=>{const x=get('blink.'+k,s);return x===null?null:x===0||x>D.blink[k][1]};
  for(const s of 'LR'){const o=s==='L'?'R':'L',a=late('r1',s),b=late('r2',s),c=late('r2o',s),d=late('r2o',o);if(a&&b&&c&&!d)add('trigeminal|'+s,'blink_in',['trigeminal|'+s,'brainstem|L','brainstem|R'],late('r1',o)===false);else if(a&&b&&d&&!c)add('facial|'+s,'blink_out',['facial|'+s,'brainstem|'+s],late('r1',o)===false);else if(a&&b===false&&c===false)add('pons|'+s,'pons',['brainstem|L','brainstem|R','trigeminal|'+s],false)}
  for(const s of 'LR'){if(v['vep|'+s]==='late')add('optic|'+s,'optic',[],false);const h=v['ssep_hand|'+s];if(h==='neck'&&!places.some(p=>p.id==='cord'))add('cord','cord',['cord','cord_half|L','cord_half|R','combined'],false);if(h==='brain')add('brainway|'+s,'brainway',['brainstem|L','brainstem|R',`thalamus|${s==='L'?'R':'L'}`,'cord'],false);if(h==='arm')add('plexus|'+s,'plexus',['plexus_up|'+s,'plexus_low|'+s],false);if(v['ssep_leg|'+s]==='late'&&!places.some(p=>['poly','sheath'].includes(p.id)))add('longway|'+s,'longway',['cord','combined','cauda','poly'],false)}}
 const has1=n=>[...nerves].some(x=>x.startsWith(n)),skip=w=>Object.values(cells).some(c=>c.why===w);
 if(kid)notes.unshift('Нормы здесь для взрослых. Для ребёнка нужны нормы его возраста, поэтому вывода нет.');
 if(skip('cold')){const cold=(th!==null&&th<32)||(tf!==null&&tf<31);notes.push(cold?'Согрейте руку до 32 °C, ногу до 31 °C и измерьте снова: холодный нерв проводит медленнее. Замедление не учтено.':'Не указана температура кисти или стопы: холодный нерв проводит медленнее. Замедление не учтено.')}
 if(skip('dist')||Object.values(cells).some(c=>c.also))notes.push('Не подтверждены расстояния как в нормах, поэтому задержки не учтены.');
 if(!enough&&nerves.size&&!kid)notes.push('Мало чисел, чтобы назвать место. Внесите ещё два соседних нерва той же руки или ноги, например '+(has1('median')||has1('ulnar')||has1('radial')?'срединный, локтевой и лучевой':'малоберцовый, большеберцовый и икроножный')+', и обязательно чувствительный ответ.');
 if(enough&&!kid&&['L','R'].filter(s=>bad('sural','samp',s)).length===1)notes.push('Икроножный нерв снижен с одной стороны: измерьте другую.');
 if(age>=70&&['L','R'].some(s=>bad('sural','samp',s)))notes.push('После 70 лет икроножный ответ бывает слабым и у здоровых.');
 const uneven=Object.keys(D.nerves).flatMap(n=>['amp','samp'].filter(m=>{const a=val(n,m,'L'),b=val(n,m,'R');return a&&b&&!bad(n,m,'L')&&!bad(n,m,'R')&&Math.min(a,b)/Math.max(a,b)<=.5}).map(()=>D.nerves[n].toLowerCase()));if(uneven.length&&!kid)notes.push(`Стороны различаются вдвое и больше, хотя обе в норме: ${[...new Set(uneven)].join(', ')}. Возможна ранняя потеря волокон, повторите измерение.`);
 const skipped=skip('cold')||skip('dist');const odd=Object.values(cells).some(c=>c.state==='bad')||['r1','r2','r2o'].some(k=>['L','R'].some(s=>{const x=get('blink.'+k,s);return x!==null&&(x===0||x>D.blink[k][1])}))||['L','R'].some(s=>{const x=get('h',s);return x!==null&&(x===0||x>D.h)})||Object.entries(v).some(([k,x])=>k.startsWith('needle.')&&x&&x!=='ok'&&x!=='fasc');
 if(odd&&enough&&!places.length&&!kid)notes.push('Есть отклонения от нормы, но на одно место они не указывают. Повторите измерение и проверьте соседние нервы и другую сторону.');
 if(enough&&!places.length&&!kid&&!skipped&&!uneven.length&&!odd)notes.push('Измеренное в норме. Это не исключает болезнь тонких волокон, корешка, мышцы и первые дни болезни.');
 if(v.recent==='yes')notes.push('Прошло меньше трёх недель: ответы и игольчатая ЭМГ могут ещё не измениться. При нужде повторите позже.');
 if(v.rising==='yes')urgent.push('Слабость нарастает за дни или недели: нужна срочная помощь, может отказать дыхание. Нормальная ЭНМГ в первые дни опасность не исключает.');
 if(v.rising==='yes'||places.some(p=>p.id==='sheath'))notes.push('Если трудно дышать или глотать, исследование не ждут.');
 return {cells,places,notes,urgent,enough,skipped,odd,nerves:nerves.size,sheath,block,single}}
// one word for a nerve in the overview
function enmgWord(D,r,n,s){const c=Object.entries(r.cells).filter(([k])=>k.startsWith(n+'.')&&k.endsWith('|'+s)),b=m=>r.cells[`${n}.${m}|${s}`]?.state==='bad',zero=m=>r.cells[`${n}.${m}|${s}`]?.v===0;if(!c.length)return ['none','—'];
 if(zero('amp')||zero('samp'))return ['bad','нет ответа'];if(r.sheath[n+'|'+s])return ['bad',r.block[n+'|'+s]?'обрыв по пути':'страдает оболочка'];if(b('cve')||b('ampe'))return ['bad',n==='ulnar'?'падает на локте':'падает у колена'];
 const low=b('amp')||b('samp'),slow=['dml','cv','scv','slat','f','ring','palm','dur'].some(b);if(low&&slow)return ['bad','слабый и медленный'];if(low)return ['bad','слабый ответ'];if(slow)return ['bad','медленный'];return c.some(([,x])=>x.state==='skip')?['skip','не учтено']:['ok','норма']}
// does it agree with the examination?
function enmgMatch(ranked,r){if(!ranked.length)return {kind:'none'};const b=ranked[0],top=ranked.filter(x=>x.left.length===b.left.length&&x.against.length===b.against.length),hit=top.find(h=>r.places.some(p=>p.refs.includes(h.id)));
 if(hit)return {kind:'yes',exam:hit.id};if(r.places.length)return {kind:'no',exam:b.id};if(!r.enough||r.skipped||r.odd)return {kind:'few',exam:b.id};
 return {kind:['brain','deep','cord'].includes(b.kind)?'fits':['nerve','poly'].includes(b.kind)?'no':'open',exam:b.id}}
// "нерв;сторона;показатель;значение"; a line that is not understood is only counted, its text is not kept
function enmgParse(D,text){
 const values={};let skipped=0;const low=x=>(x||'').trim().toLowerCase().replace(/ё/g,'е'),nerve=[[/средин|median/,'median'],[/локтев|ulnar/,'ulnar'],[/малоберц|peron|fibul/,'fibular'],[/большеберц|tibial/,'tibial'],[/икронож|sural/,'sural'],[/лучев|radial/,'radial']];
 const measure=(x,n)=>{const s=/чувств|сенс|sens/.test(x)||n==='sural'||n==='radial',e=/локт|колен|elbow|knee/.test(x);if(/разниц/.test(x))return /ладон/.test(x)?'palm':'ring';if(/длительн|duration/.test(x))return /дальн|прокс|prox/.test(x)?'durp':'dur';if(/f-?волн|^f\b/.test(x))return 'f';if(/скорост|veloc|^cv|ncv/.test(x))return s?'scv':e?'cve':'cv';if(/задерж|латент|laten|dml/.test(x))return s?'slat':'dml';if(/ответ|амплит|ampl/.test(x))return s?'samp':e?'ampe':/дальн|прокс|prox/.test(x)?'ampp':'amp';return null};
 for(const line of String(text).slice(0,200000).split(/\r?\n/)){if(!line.trim())continue;const c=line.replace(/^\uFEFF/,'').split(line.includes(';')?';':line.includes('\t')?'\t':',').map(low);if(c[0]==='нерв'||c[0]==='nerve')continue;if(c.length>3&&!c[3])continue;
  const none=/^(нет|нет ответа|absent|no)$/.test(c[3]||''),x=none?0:/^\d+([.,]\d+)?$/.test(c[3]||'')?+c[3].replace(',','.'):null,s=/^(п|r)/.test(c[1]||'')?'R':/^(л|l)/.test(c[1]||'')?'L':null;let key=null,min=0,max=0;
  if(x!==null){if(/^возраст/.test(c[0])){key='age';min=1;max=120}else if(/^температура (кист|рук)/.test(c[0])){key='temp_hand';min=15;max=42}else if(/^температура (стоп|ног)/.test(c[0])){key='temp_foot';min=15;max=42}
   else if(/^h-?рефлекс/.test(c[0])&&s){key='h|'+s;max=100}else if(/^ответ после/.test(c[0])){key='effort';max=1000}else if(/^мигательный/.test(c[0])&&s){const k=Object.keys(D.blink).find(k=>low(D.blink[k][0])===c[2]);if(k){key=`blink.${k}|${s}`;max=150}}else if(/^частая/.test(c[0])){const k=Object.keys(D.rns).find(k=>low(D.rns[k])===c[2]);if(k){key='rns.'+k;max=100}}
   else{const n=nerve.find(q=>q[0].test(c[0]))?.[1],m=n&&measure(c[2]||'',n);if(n&&s&&m&&D.rows[n].includes(m)){key=`${n}.${m}|${s}`;[min,max]=D.measures[m].slice(3);if(none&&!['amp','ampp','ampe','samp','f'].includes(m))key=null}}}
  if(key&&x>=min&&x<=max)values[key]=x;else skipped++}
 return {values,skipped}}
if(typeof module!=='undefined')module.exports={enmgRead,enmgWord,enmgMatch,enmgParse};
