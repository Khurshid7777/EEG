// The sheet about one person (increment 217). Pure function, tested in node. It invents nothing: it only gathers what the sections say.
// s: {marks, from, enmg, ear, veg, eeg, norm, own}; every entered value becomes one row {test,key,name,value,norm,state:'bad'|'ok'|'skip'|'info',why}
function sumRead(D,B,s,F){
 const rows=[],SD={L:'слева',R:'справа'},num=x=>x===0?'нет ответа':String(Math.round(x*100)/100).replace('.',','),n1=x=>String(x).replace('.',','),has=x=>x!==undefined&&x!==''&&x!==null,yn={yes:'да',no:'нет'},put=(test,key,name,value,state,norm,why)=>rows.push({test,key,name,value:String(value),state,norm:norm||'',why:why||''}),low=x=>/^[A-Za-z]|^ЭЭГ|^ЭНМГ/.test(x)?x:x[0].toLowerCase()+x.slice(1);
 const near={ampe:'не меньше 80% ответа ниже этого места',cve:'не медленнее соседнего участка на 10 м/с',ampp:'не меньше 70% ответа с ближней точки',durp:'не длиннее ответа с ближней точки на 30%'};
 const marks=s.marks||{},E=B.exam;
 for(const k of Object.keys(marks).filter(k=>marks[k])){const [t,d]=k.split('|'),q=E.tests[t],v=marks[k];if(q)put('exam',k,`${q.name}, ${SD[d]}`,({power:{ok:'норма',bad:'слабо'},sense:{ok:'норма',bad:'снижена'},reflex:{ok:'норма',low:'снижен',high:'оживлён'},sign:{ok:'нет',bad:'есть'}})[q.kind][v],v==='ok'?'ok':'bad');else put('exam',k,E.midline[t].name,v==='ok'?'нет':'да',v==='ok'?'ok':t==='old'?'info':'bad')}
 // nerves and muscles
 const v=s.enmg||{};if(Object.keys(v).length){const G=B.enmg,r=F.enmgRead(G,E,v,s.norm||'preston',s.own),lim=s.norm==='own'?{...G.norms.preston.lim,...(s.own||{})}:G.norms[s.norm||'preston'].lim,who={age:['Возраст',''],temp_hand:['Температура кисти',' °C'],temp_foot:['Температура стопы',' °C']},ask={dist:'Расстояния между электродами обычные',recent:'Болеет меньше трёх недель',rising:'Слабость быстро нарастает'};
  for(const k of Object.keys(v).filter(k=>has(v[k]))){const [a,d]=k.split('|'),[g,m]=a.split('.'),x=v[k];
   if(who[k])put('enmg',k,who[k][0],n1(x)+who[k][1],'info');else if(ask[k])put('enmg',k,ask[k],yn[x]||x,k==='rising'&&x==='yes'?'bad':'info');
   else if(G.nerves[g]){const c=r.cells[k],l=lim[a];put('enmg',k,`${G.nerves[g]} нерв ${SD[d]}: ${low(G.measures[m][0])}`,num(x)+(x===0?'':' '+G.measures[m][1]),!c||(l===undefined&&c.state==='ok'&&!has(v[`${g}.${{ampp:'amp',ampe:'ampp',cve:'cv',durp:'dur'}[m]}|${d}`]))?'info':c.state==='bad'?'bad':c.state==='skip'?'skip':c.state==='ok'?'ok':'info',l===undefined?(g==='tibial'&&m==='ampp'?'не меньше половины ответа у стопы':near[m]||''):(G.measures[m][2]==='low'?'не ниже ':'не выше ')+n1(l),c?.state==='skip'?'хуже нормы; '+[c.why==='cold'&&'не указана температура или холодно',(c.why==='dist'||c.also)&&'не подтверждены расстояния'].filter(Boolean).join(', '):'')}
   else if(g==='needle')put('enmg',k,`Игла, ${low(G.muscles[m])} ${SD[d]}`,G.needle.find(y=>y[0]===x)?.[1]||x,x==='ok'?'ok':'bad');
   else if(g==='rns')put('enmg',k,`Частая стимуляция, ${low(G.rns[m])}: падение ответа`,n1(x)+'%',x>=10?'bad':'ok','меньше 10%');
   else if(k==='effort')put('enmg',k,'Рост ответа после усилия',n1(x)+'%',x>=60?'bad':'ok','меньше 60%');
   else if(g==='h')put('enmg',k,`H-рефлекс ${SD[d]}`,num(x)+(x===0?'':' мс'),x===0||x>G.h?'bad':'ok','не выше '+G.h);
   else if(g==='blink')put('enmg',k,`Мигательный рефлекс ${G.blink[m][0]}, раздражали ${SD[d]}`,num(x)+(x===0?'':' мс'),x===0||x>G.blink[m][1]?'bad':'ok','не позже '+G.blink[m][1]);
   else if(G.ep[a])put('enmg',k,`${G.ep[a][0]} ${SD[d]}`,G.ep[a][1].find(y=>y[0]===x)?.[1]||x,x==='ok'?'ok':'bad');
   else put('enmg',k,k,x,'info')}}
 // hearing
 const e=s.ear||{};if(Object.keys(e).length){const r=F.earRead(B.ear,e),N={i:'первый пик',iii:'третий пик',v:'пятый пик',ai:'высота первого пика',av:'высота пятого пика'},A={age:'Возраст',sex:'Пол',loud:'Громкость 80 дБ над порогом',cool:'Тело охлаждено',sudden:'Слух пропал внезапно',ill:'Сейчас плохо (спутан, слабеет, двоится, немеет, трудно дышать или глотать)'};
  for(const k of Object.keys(e).filter(k=>has(e[k]))){const [a,d]=k.split('|'),c=r.cells[k];if(N[a]&&d){const zero=e[k]===0;put('ear',k,`Ухо ${SD[d]}: ${N[a]}`,zero?'пика нет':n1(e[k])+(a[0]==='a'?' мкВ':' мс'),zero&&a[0]!=='a'?'bad':c?(c.state==='skip'?'skip':c.state):'info',c?'не позже '+n1(c.lim):'',c?.state==='skip'?'не подтверждены громкость, возраст или тепло':'')}
   else put('ear',k,A[k]||k,k==='sex'?(e[k]==='M'?'мужской':'женский'):yn[e[k]]||n1(e[k]),['sudden','ill'].includes(k)&&e[k]==='yes'?'bad':'info')}}
 // pulse, pressure, sweat
 const w=s.veg||{};if(Object.keys(w).length){const r=F.autoRead(B.veg,w),W={s:'верхнее давление',d:'нижнее давление',h:'пульс'},P={0:'Лёжа',1:'Стоя, 1-я минута',3:'Стоя, 3-я минута',10:'Стоя, 10-я минута'},Q={ei:'Глубокое дыхание, отношение пульса',vr:'Натуживание, отношение пульса',r30:'Вставание, 30:15'},A={rhythm:'Ритм сердца правильный, стимулятора нет',pills:'Таблетки от давления или для сердца',dry:'Понос, рвота, мало пьёт, малокровие',bleed:'Чёрный стул или кровотечение',ill:'Сейчас плохо (спутан, слабеет, двоится, немеет, трудно дышать, жар, сильная головная боль или плохо видит)',preg:'Беременность'},worry={rhythm:'no',pills:'yes',dry:'yes',bleed:'yes',ill:'yes'};
  for(const k of Object.keys(w).filter(k=>has(w[k]))){const x=w[k],m=k.match(/^([sdh])(0|1|3|10)$/),[a,d]=k.split('|');
   if(m){const f=r.cells[m[2]]?.fall,t=+m[2],bad=m[2]==='0'?(m[1]==='s'&&(x<90||x>=180))||(m[1]==='d'&&x>=120)||(m[1]==='h'&&(x<40||x>130)):(m[1]==='s'&&((f&&f.a!==null&&f.a>=(r.high?30:20))||x<80))||(m[1]==='d'&&f&&f.b!==null&&f.b>=10)||(m[1]==='h'&&(x<40||r.places.some(p=>p.id==='race')&&r.cells[t].rise>=30));put('veg',k,`${P[m[2]]}: ${W[m[1]]}`,n1(x)+(m[1]==='h'?'':' мм рт. ст.'),bad?'bad':'ok',m[2]==='0'||m[1]==='h'?'':`падение меньше ${m[1]==='d'?10:r.high?30:20}`)}
   else if(Q[k]){const c=r.cells[k];put('veg',k,Q[k],n1(x),c?c.state:'info',c?.lim?'не ниже '+n1(c.lim):'',c?.state==='skip'?(w.rhythm==='no'?'ритм неправильный':!has(w.age)?'не указан возраст':'норма не подходит или число неверное'):'')}
   else if(a==='foot'||a==='hand'){const c=r.cells[k];put('veg',k,`Пот, ${a==='foot'?'стопа':'кисть'} ${SD[d]}`,n1(x)+' мкСм',c.state,'от '+c.lim)}
   else if(k==='faint')put('veg',k,'Обмороки',{no:'не было',stand:'только стоя или при вставании',bad:'при нагрузке, лёжа, с болью в груди или перебоями'}[x],x==='no'?'ok':'bad');
   else if(k==='age')put('veg',k,'Возраст',n1(x),'info');else if(k==='sex')put('veg',k,'Пол',x==='M'?'мужской':'женский','info');
   else put('veg',k,A[k]||k,yn[x]||x,worry[k]===x?'bad':k==='preg'&&x==='yes'?'info':'ok')}}
 const g=s.eeg||{};if(g.kind){const f=(l,k)=>l.find(x=>x[0]===k)?.[1];put('eeg','kind','Заключение ЭЭГ',f(D.eeg.kind,g.kind)+(g.area&&g.side?`: ${f(D.eeg.area,g.area)} ${SD[g.side]}`:''),g.kind==='ok'?'ok':'bad')}
 const r=F.wholeRead(D,B,{marks,enmg:v,ear:e,veg:w,eeg:g,norm:s.norm,own:s.own},F),tests=Object.entries(r.tests).map(([k,t])=>({key:k,name:D.tests[k],state:t.state,text:t.text})),hush=F.quiet(marks);
 const empty=!rows.length,calm=!!r.calm&&!r.urgent.length&&!hush&&rows.every(x=>x.state!=='skip'&&x.state!=='bad');
 return {rows,tests,places:r.places.slice(0,4),more:Math.max(0,r.places.length-4),apart:r.apart,urgent:r.urgent,quiet:hush,next:r.next,missing:Object.keys(D.tests).filter(k=>!r.tests[k]).map(k=>D.tests[k]),unsure:tests.filter(t=>t.state==='unsure').map(t=>t.name),calm,empty,
  source:s.from&&s.from!=='осмотр из файла'?`Отметки осмотра взяты из учебной картины (${s.from}), это не осмотр человека.`:''}}
// one person in a file: only what was entered; no name, no code. A file is not trusted: unknown keys and values are left out and counted
function personPack(s){const o={kind:'nerve_person',version:1};for(const k of ['marks','enmg','ear','veg','eeg','own','line'])if(s[k]&&Object.keys(s[k]).length)o[k]=s[k];if(s.from)o.from=s.from;if(s.norm)o.norm=s.norm;if(s.skin)o.skin=s.skin;return JSON.stringify(o,null,1)}
function personRead(D,B,text){
 let o;try{o=JSON.parse(text)}catch(e){return {ok:false,why:'Это не файл с этой страницы.'}}
 if(!o||o.kind!=='nerve_person')return {ok:false,why:o&&o.kind==='nerve_exam'?'Это файл одного осмотра: откройте его в разделе «Осмотр».':'Это не файл с этой страницы.'};
 if(o.version!==1)return {ok:false,why:'Файл сохранён более новой страницей. Откройте его на ней.'};
 let skipped=0;const own=(x,k)=>Object.prototype.hasOwnProperty.call(x,k),num=(x,lo,hi)=>typeof x==='number'&&isFinite(x)&&x>=lo&&x<=hi,yn=x=>x==='yes'||x==='no',side=d=>d==='L'||d==='R',G=B.enmg,E=B.exam,
  take=(src,test)=>{const r={};if(src&&typeof src==='object')for(const k of Object.keys(src)){if(k!=='__proto__'&&test(k,src[k]))r[k]=src[k];else skipped++}return r},
  lists={power:['ok','bad'],sense:['ok','bad'],sign:['ok','bad'],reflex:['ok','low','high']};
 const marks=take(o.marks,(k,x)=>{const [t,d]=k.split('|');return own(E.tests,t)?side(d)&&lists[E.tests[t].kind].includes(x):own(E.midline,t)&&d==='M'&&['ok','bad'].includes(x)});
 const enmg=take(o.enmg,(k,x)=>{const [a,d]=k.split('|'),[g,m]=a.split('.');if(k==='age')return num(x,0,120);if(k==='temp_hand'||k==='temp_foot')return num(x,10,45);if(['dist','recent','rising'].includes(k))return yn(x);if(k==='effort')return num(x,-100,2000);if(g==='rns')return own(G.rns,m)&&!d&&num(x,-100,100);
  if(!side(d))return false;if(g==='h')return num(x,0,120);if(own(G.nerves,g))return G.rows[g].includes(m)&&(x===0||num(x,G.measures[m][3],G.measures[m][4]));if(g==='needle')return own(G.muscles,m)&&G.needle.some(y=>y[0]===x);if(g==='blink')return own(G.blink,m)&&num(x,0,200);return own(G.ep,a)&&G.ep[a][1].some(y=>y[0]===x)});
 const ear=take(o.ear,(k,x)=>{const [a,d]=k.split('|');if(d!==undefined)return side(d)&&['i','iii','v','ai','av'].includes(a)&&num(x,0,20);return k==='age'?num(x,0,120):k==='sex'?['M','F'].includes(x):['loud','cool','sudden','ill'].includes(k)&&yn(x)});
 const veg=take(o.veg,(k,x)=>{if(/^[sdh](0|1|3|10)$/.test(k))return num(x,10,300);if(/^(foot|hand)\|[LR]$/.test(k))return num(x,0,120);if(['ei','vr','r30'].includes(k))return num(x,.1,10);return k==='age'?num(x,0,120):k==='sex'?['M','F'].includes(x):k==='faint'?['no','stand','bad'].includes(x):['rhythm','pills','dry','bleed','ill','preg'].includes(k)&&yn(x)});
 const eeg=take(o.eeg,(k,x)=>['kind','area','side'].includes(k)&&D.eeg[k].some(y=>y[0]===x)),norms=take(o.own,(k,x)=>own(G.norms.preston.lim,k)&&num(x,0,200));
 const line=take(o.line,(k,x)=>k==='since'?['d3','d10','d21','late'].includes(x):/^tms\|(hand|leg)\|[LR]$/.test(k)&&['ok','central','low'].includes(x));
 const from=typeof o.from==='string'?o.from.replace(/[<>&"]/g,'').slice(0,120):'',norm=o.norm==='own'||(typeof o.norm==='string'&&own(G.norms,o.norm))?o.norm:'preston',skin=typeof o.skin==='string'&&/^[A-Za-z0-9+/=]{0,200000}$/.test(o.skin)?o.skin:'';
 return {ok:true,skipped,state:{marks,enmg,ear,veg,eeg,line,own:norms,from,norm,skin}}}
if(typeof module!=='undefined')module.exports={sumRead,personPack,personRead};
