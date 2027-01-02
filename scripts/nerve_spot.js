// One place on one nerve (increment 246). Pure functions, tested in node.
// v, one visit: {d:'2027-01-02', id, side:'L'|'R', kind:''|'slow'|'block'|'loss'|'none', force:''|'0'..'5', numb:''|'no'|'part'|'full', note}
// For every point of the lines: how far it is along the nerve from the place (metres, minus above) and whether the signal reaches it only through the place.
function spotTree(lines,at){const P=[],L=[],adj=[],hyp=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]),join=(a,b)=>{const w=hyp(P[a],P[b]);adj[a].push([b,w]);adj[b].push([a,w])};
 lines.forEach((l,i)=>l.forEach((p,j)=>{P.push(p);L.push(i);adj.push([]);if(j)join(P.length-2,P.length-1)}));
 const first=lines.map((_,i)=>L.indexOf(i)),src=[];
 // a line that begins on another one is its branch; the others begin at the spine
 first.forEach((a,i)=>{let b=-1,w=.008;for(let k=0;k<P.length;k++)if(L[k]!==i){const h=hyp(P[k],P[a]);if(h<w){w=h;b=k}}
  const start=b>=0&&first.includes(b);if(b>=0)join(a,b);if(b<0||(start&&L[b]>i&&!lines.some((l,q)=>q!==i&&q!==L[b]&&l.slice(1).some(p=>hyp(p,P[a])<.008))))src.push(a)});
 // lines that end together (several roots into one trunk)
 lines.forEach((l,i)=>{const e=first[i]+l.length-1;for(let k=0;k<P.length;k++)if(L[k]!==i&&hyp(P[k],P[e])<1e-6)join(e,k)});
 const far=s=>{const d=P.map(()=>1e9),done=P.map(()=>false);for(const x of s)d[x]=0;for(;;){let u=-1;for(let k=0;k<d.length;k++)if(!done[k]&&d[k]<1e8&&(u<0||d[k]<d[u]))u=k;if(u<0)return d;done[u]=true;for(const [b,w] of adj[u])if(d[u]+w<d[b])d[b]=d[u]+w}};
 const d0=far(src.length?src:[0]);let s=0;P.forEach((p,k)=>{if(hyp(p,at)<hyp(P[s],at))s=k});const ds=far([s]);let n=0;
 return lines.map(l=>l.map(()=>{const k=n++;return [d0[k]-d0[s],d0[k]>=d0[s]&&Math.abs(d0[s]+ds[k]-d0[k])<1e-6?1:0]}))}
// what the figure shows: fibres of seven that carry the signal below the place, late or not, fallen apart or not
function spotFlow(B,v){const k=B.kinds[v.kind];return {pass:k?k[4]:7,late:v.kind==='slow'||v.kind==='block',gone:v.kind==='loss',hurt:!!k}}
function spotRead(B,v,G,eeg){const p=B.places[v.id],k=B.kinds[v.kind],f=v.force===''||v.force===undefined?null:+v.force,warn=[];if(!p)return null;
 if(f!==null&&f<5&&!p.muscles.length)warn.push('От этого места сила мышц, которые проверяет страница, не зависит. Слабость ищут в другом месте.');
 if(k&&f!==null&&p.muscles.length){if(v.kind==='slow'&&f<5)warn.push('Одно замедление слабости обычно не даёт. Подумайте, не гаснет ли часть сигнала и не погибли ли волокна.');
  if(v.kind==='none'&&f>=1)warn.push('Движение есть: либо часть сигнала проходит, либо помогают другие мышцы. Проверьте саму мышцу.');
  if((v.kind==='block'||v.kind==='loss')&&f===5)warn.push('Сила обычная. Если выпала часть волокон, этого может не быть заметно; сверьте с числами ЭНМГ.')}
 if((v.numb==='part'||v.numb==='full')&&!p.skin.length)warn.push('Кожи у этого нерва в этом месте нет. Онемение ищут в другом месте.');
 if(v.kind==='none'&&v.numb==='no'&&p.skin.length)warn.push('Кожа чувствует: либо часть сигнала проходит, либо участок перекрывают соседние нервы.');
 const e=eeg&&eeg.kind;
 return {name:p.name,where:p.where,muscles:p.muscles,skin:p.skin.length>0,feels:p.feels,kindfeel:k?k[3][p.fibres]:'',stays:p.stays,red:p.red,warn,
  enmg:(k?(p.fibres==='sense'&&v.kind==='loss'?'Ответ чувствительных волокон слабый или пропал.':k[2]):'Выберите, что здесь произошло, и станет видно, чего ждать от ЭНМГ.')+(G.nerves[p.nerve]?'':' В таблицу ЭНМГ этой страницы такой нерв не входит: его исследуют отдельно.')+(p.above?'':' Выше этого места нерв обычно не раздражают, поэтому обычный ответ ниже места блок не исключает.'),
  eeg:!e?'Нерв на ЭЭГ не виден: если страдает только он, она обычная.':e==='ok'?'ЭЭГ без изменений. Болезни нерва это не противоречит, но и не подтверждает её. Инсульт обычная ЭЭГ не исключает.':'На ЭЭГ есть изменения. Болезнь этого нерва их не объясняет. Что они значат, решает врач: причиной бывают и сонливость, и лекарства, и болезнь мозга.'}}
// places named by the conduction studies: r is the answer of enmgRead. "Fibres of one nerve suffer" names no place and is left out
function spotEnmg(B,r){const out=[];for(const q of (r&&r.places)||[]){const [n,s]=String(q.id).split('|'),id=Object.prototype.hasOwnProperty.call(B.enmg,n)?B.enmg[n]:null;if(!id||(s!=='L'&&s!=='R')||q.text==='fibre')continue;
  const c=m=>r.cells[`${n}.${m}|${s}`],bad=m=>c(m)&&c(m).state==='bad',v=m=>c(m)?c(m).v:null,low=bad('amp')||v('amp')===0,wrist=n==='median',kind=low?'loss':v('ampe')===0?'none':bad('ampe')?'block':'slow';
  out.push({id,side:s,kind,why:v('amp')===0?'Ответа этой мышцы нет. Проходит ли сигнал к другим мышцам, проверяют отдельно.'
   :kind==='loss'?(wrist?'Ответ мышцы слабый. Погибли волокна или сигнал гаснет в канале, различает раздражение на ладони.':'Ответ мышцы слабый уже ниже места.')+(v('ampe')!==null&&v('ampp')&&v('ampe')<.8*v('ampp')?' Выше места ответ ещё слабее: часть сигнала, возможно, гаснет здесь.':'')
   :kind==='none'?'Ниже места ответ обычный, выше места ответа нет: полный блок или первые дни после перерыва волокон.'
   :kind==='block'?'Ниже места ответ обычный, выше места слабее. В первые 7–10 дней так же выглядит и перерыв волокон, поэтому исследование повторяют.'
   :'Через место сигнал идёт медленно. '+(v('amp')===null?'Ответ мышцы не внесён.':'Ответ мышцы не снижен.')+(bad('samp')?' Чувствительный ответ снижен: часть этих волокон могла погибнуть.':'')})}return out}
const spotSort=l=>l.map((v,i)=>[v,i]).sort((a,b)=>a[0].d<b[0].d?-1:a[0].d>b[0].d?1:a[1]-b[1]).map(x=>x[0]),spotSame=(a,b)=>a.id===b.id&&a.side===b.side;
const spotDay=d=>d.split('-').reverse().join('.');
// what was and what is, in the words of the visits; nothing is foretold
const SOON=' Покажите врачу, не откладывая.';
function spotCompare(B,a,b){const out=[],has=x=>x!==''&&x!==undefined,nm=n=>B.numb.find(x=>x[0]===n)[1];
 if(has(a.force)&&has(b.force))out.push(+b.force>+a.force?`Сила выросла: было ${a.force}, стало ${b.force}.`:+b.force<+a.force?`Сила упала: было ${a.force}, стало ${b.force}.${SOON}`:`Сила прежняя: ${b.force}.`);
 if(has(a.numb)&&has(b.numb)){const o=['no','part','full'],x=o.indexOf(a.numb),y=o.indexOf(b.numb);out.push(y<x?`Чувство лучше: было «${nm(a.numb)}», стало «${nm(b.numb)}».`:y>x?`Чувство хуже: было «${nm(a.numb)}», стало «${nm(b.numb)}».${SOON}`:`Чувство прежнее: ${nm(b.numb)}.`)}
 if(has(a.kind)&&has(b.kind))out.push(a.kind===b.kind?`Что в нерве: без перемен, ${B.kinds[b.kind][0].toLowerCase()}.`:`Что в нерве: было «${B.kinds[a.kind][0].toLowerCase()}», стало «${B.kinds[b.kind][0].toLowerCase()}».${B.kinds[b.kind][4]<B.kinds[a.kind][4]||(a.kind==='block'&&b.kind==='loss')?SOON:''}`);
 return out.length?out:['Сравнить нечего: в одном из осмотров нет ни силы, ни чувства, ни вида повреждения.']}
// visits from a file are not trusted: unknown ones are left out and counted
function spotClean(B,src){const out=[];let skipped=0;const own=(x,k)=>typeof k==='string'&&Object.prototype.hasOwnProperty.call(x,k),day=d=>typeof d==='string'&&/^(19|20)\d\d-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$/.test(d)&&new Date(d+'T00:00:00Z').toISOString().slice(0,10)===d;
 if(src===undefined)return {list:out,skipped};if(!Array.isArray(src))return {list:out,skipped:1};
 for(const v of src){if(out.length>=60||!v||typeof v!=='object'||!day(v.d)||!own(B.places,v.id)||(v.side!=='L'&&v.side!=='R')){skipped++;continue}
  const r={d:v.d,id:v.id,side:v.side,kind:'',force:'',numb:'',note:''};
  if(v.kind){if(own(B.kinds,v.kind))r.kind=v.kind;else skipped++}if(v.force!==undefined&&v.force!==''){if(B.force.some(x=>x[0]===v.force))r.force=v.force;else skipped++}if(v.numb){if(B.numb.some(x=>x[0]===v.numb))r.numb=v.numb;else skipped++}
  if(v.note){if(typeof v.note==='string')r.note=v.note.slice(0,200);else skipped++}out.push(r)}
 return {list:spotSort(out),skipped}}
// for the sheet: every place with its visits and the change from the first to the last
function spotSum(B,list){const g=[];for(const v of spotSort(list||[])){const x=g.find(y=>spotSame(y.visits[0],v));if(x)x.visits.push(v);else g.push({visits:[v]})}
 const SD={L:'слева',R:'справа'},w=(l,k)=>(l.find(x=>x[0]===k)||[])[1];
 return g.map(x=>{const p=B.places[x.visits[0].id];return {title:`${p.name}, ${SD[x.visits[0].side]}: ${p.where}`,red:p.red,
  rows:x.visits.map(v=>({day:spotDay(v.d),text:[v.kind&&B.kinds[v.kind][0].toLowerCase(),v.force!==''&&`сила ${v.force} из 5`,v.numb&&`кожа ${w(B.numb,v.numb)}`,v.note].filter(Boolean).join('; ')||'место отмечено'})),
  change:x.visits.length>1?spotCompare(B,x.visits[0],x.visits.at(-1)):[]}})}
if(typeof module!=='undefined')module.exports={spotTree,spotFlow,spotRead,spotEnmg,spotCompare,spotClean,spotSum,spotSort};
