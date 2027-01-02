// The first screen («what do you have?») and the sheet about one person
const SF={rank,urgent,quiet,enmgRead,earRead,autoRead,wholeRead},SG=[['exam','Осмотр'],['enmg','ЭНМГ и вызванные потенциалы'],['ear','Слуховые потенциалы'],['veg','Пульс, давление, пот'],['eeg','ЭЭГ']];
// only the reader's own numbers: an example opened in a section never gets on the sheet
const sown=()=>({marks:ownMarks||marks,from:ownMarks?'':mfrom,enmg:eback||ev,ear:aback||av,veg:vback||vv,eeg:we.kind?we:{},line:wl,norm:eset,own:eown});
const painted=()=>paint.some(x=>x);
function goTab(k,id){$('tabs').querySelector(`[data-k=${k}]`).click();setTimeout(()=>{if(id)$(id).scrollIntoView({block:'start'});else totop()},0)}
function startPanel(){if(tab!=='start')return;const s=sown(),n={exam:Object.keys(s.marks).length,enmg:Object.keys(s.enmg).length,ear:Object.keys(s.ear).length,veg:Object.keys(s.veg).length,eeg:s.eeg.kind?1:0},told=Object.keys(qv).length+Object.keys(qc).length,any=told>0||Object.values(n).some(x=>x)||painted()||Object.keys(s.line).length>0;
 $('st_have').hidden=!any;if(any)$('st_have').innerHTML=`<b>Уже внесено в этом браузере</b><p>${[...SG.filter(([k])=>n[k]).map(([k,t])=>`${t}: ${n[k]}`),...(told?['рассказ о событии']:[]),...(painted()?['карта онемения закрашена']:[])].join('; ')}.</p><p class="n">Если это другой человек, начните заново: иначе данные двух людей смешаются.</p><div class="bar"><button id="st_sum" class="main">Открыть итог</button><button id="st_new">Начать нового человека</button></div>`;
 if(any){$('st_sum').onclick=()=>goTab('sum');$('st_new').onclick=anew}
 const c=$('st_why');if(!c.options.length){c.innerHTML='<option value="">Выбрать жалобу…</option>'+Object.keys(E.complaints).map(x=>`<option>${x}</option>`).join('');c.onchange=()=>{if(!c.value)return;why=c.value;c.value='';goTab('exam',phone()?'tests':'why');$('why').value=why}}
 for(const b of $('t_start').querySelectorAll('[data-go]'))b.onclick=()=>goTab(b.dataset.go,b.dataset.at)}
function anew(){if(!confirm('Стереть всё внесённое во всех разделах и начать нового человека? Вернуть будет нельзя. Если данные ещё нужны, нажмите «Отмена» и сохраните их: «Итог», «Сохранить в файл».'))return;
 clearAll();
 for(const k of ['nerve_exam','nerve_enmg','nerve_ear','nerve_auto','nerve_whole_eeg','nerve_line','nerve_event','nerve_event_kid'])keep(k,{});try{localStorage.removeItem('nerve_skin')}catch(e){}
 for(const i of ['sm_msg','st_msg'])$(i).textContent='';skinDirty=true;tab='start';mode='exam';ui();$('st_msg').textContent='Всё стёрто. Можно начинать нового человека.';totop()}
function sumPanel(){document.body.dataset.tab=tab;if(tab!=='sum')return;const r=sumRead(WH,WB,sown(),SF),st=t=>({ok:['ok','в норме'],bad:['bad','отклонение'],unsure:['skip','вывода нет']})[t.state];$('sm_date').textContent=new Date().toLocaleDateString('ru-RU');
 let h=r.urgent.map(x=>`<div class="red" role="alert">${x}</div>`).join('')+(r.quiet?`<div class="warn">${r.quiet}</div>`:'')+(r.source?`<div class="warn">${r.source}</div>`:'');
 if(r.empty)h+='<p>Пока ничего не внесено. Откройте «Начало» и выберите, что у вас есть.</p>';else{
  h+='<h3>Где искать причину</h3>'+(r.places.length?'<ol>'+r.places.map(p=>`<li><b>${p.name}</b><div class="n">Указывает: ${p.by.map(k=>low1(WH.tests[k])).join(', ')}.${p.against.length?` Не сходится: ${p.against.map(k=>low1(WH.tests[k])).join(', ')}.`:''}${p.open.length?` Норма, но не исключает: ${p.open.map(k=>low1(WH.tests[k])).join(', ')}.`:''}</div></li>`).join('')+'</ol>'+(r.more?`<p class="n">И ещё мест: ${r.more}.</p>`:'')+(r.apart?'<p>Исследования указывают в разные стороны: возможны две причины или ошибка измерения.</p>':''):`<p>${r.calm?WH_CALM:'<b>Место не названо.</b> Это не значит, что всё в норме: '+(r.rows.some(x=>x.state==='skip')?'часть чисел хуже нормы, но не учтена.':'данных для вывода мало.')}</p>`);
  h+=lshort(sown());
  const sec=(state,title)=>{const g=SG.map(([k,t])=>[t,r.rows.filter(x=>x.test===k&&x.state===state)]).filter(x=>x[1].length);if(!g.length)return '';
   if(state==='bad'||state==='skip')return `<h3>${title}</h3><table class="sm"><tr><th>Что</th><th>Результат</th><th>${state==='bad'?'Норма':'Почему'}</th></tr>${g.map(([t,l])=>`<tr><td colspan="3"><b>${t}</b></td></tr>`+l.map(x=>`<tr><td>${esc(x.name)}</td><td>${esc(x.value)}</td><td>${esc(state==='bad'?x.norm:x.why+(x.norm?` (норма ${x.norm})`:''))}</td></tr>`).join('')).join('')}</table>`;
   return `<h3>${title}</h3>${g.map(([t,l])=>{const m=new Map();for(const x of l){const i=x.name.indexOf(': '),k=i>0?x.name.slice(0,i):'';if(!m.has(k))m.set(k,[]);m.get(k).push(`${esc(low1(i>0?x.name.slice(i+2):x.name))} ${i>0?'':'— '}${esc(x.value)}`)}return `<p class="n" style="margin:8px 0 2px"><b>${t}</b></p>${[...m].map(([k,v])=>`<div class="n">${k?`<b>${esc(k)}:</b> `:''}${v.join('; ')}.</div>`).join('')}`}).join('')}`};
  h+=sec('bad','Отклонения')+sec('skip','Не учтено')+sec('ok','В норме')+sec('info','Сведения и числа без предела нормы')+(painted()?'<p class="n">Карта онемения закрашена: она печатается отдельно, из своего раздела.</p>':'');
  if(r.next.length)h+=`<h3>Чем проверяют первое место</h3><ul>${r.next.map(x=>`<li>${x[0].toUpperCase()+x.slice(1)}</li>`).join('')}</ul>`;
  h+=`<p class="n"><b>Сделано:</b> ${r.tests.map(t=>`${low1(t.name)} (${st(t)[1]})`).join(', ')||'ничего'}. <b>Не внесено:</b> ${r.missing.map(low1).join(', ')||'всё внесено'}.</p>`}
 $('sum_out').innerHTML=h}
const low1=x=>/^[A-Za-z]|^ЭЭГ|^ЭНМГ/.test(x)?x:x[0].toLowerCase()+x.slice(1),WH_CALM='Во всём, что внесено, отклонений нет. Это не значит, что человек здоров: часть болезней эти исследования не видят.';
const clearAll=()=>{if(ownMarks)endCase();marks={};mback=null;mfrom='';why='';ev={};eback=null;epre='';av={};aback=null;apre='';vv={};vback=null;vpre='';we={};wl={};wex='';qv={};qc={};paint.fill(0);$('why').value='';$('sm_code').value=''};
const skinText=()=>{if(!painted())return '';const u=new Uint8Array(Math.ceil(paint.length/8));for(let i=0;i<paint.length;i++)if(paint[i])u[i>>3]|=1<<(i&7);let t='';for(const x of u)t+=String.fromCharCode(x);return btoa(t)};
function saveAll(){const t=personPack({...sown(),skin:skinText()}),a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'application/json'}));a.download='itog_'+new Date().toISOString().slice(0,10)+'.json';document.body.append(a);a.click();a.remove()}
async function openAll(e){const f=e.target.files[0];e.target.value='';if(!f)return;const r=personRead(WH,WB,f.size>3e6?'':await f.text()),msg=x=>{for(const i of ['sm_msg','st_msg'])$(i).textContent=x};if(!r.ok){msg(r.why);return}
 const s=sown(),any=[s.marks,s.enmg,s.ear,s.veg,s.eeg,s.line].some(x=>Object.keys(x).length)||painted();if(any&&!confirm('Внесённое сейчас будет заменено данными из файла. Открыть файл?'))return;
 clearAll();const q=r.state;marks=q.marks;mfrom=q.from;ev=q.enmg;av=q.ear;vv=q.veg;we=q.eeg;eset=q.norm;if(Object.keys(q.own).length)eown=q.own;
 try{const u=q.skin?b8(q.skin):null;if(u&&u.length===Math.ceil(paint.length/8))for(let i=0;i<paint.length;i++)paint[i]=u[i>>3]>>(i&7)&1}catch(x){}
 keep('nerve_exam',marks);keep('nerve_enmg',ev);keep('nerve_ear',av);keep('nerve_auto',vv);keep('nerve_whole_eeg',we);wl=q.line||{};keep('nerve_line',wl);if(eset==='own')keep('nerve_enmg_norm',eown);if(painted())keepSkin();else try{localStorage.removeItem('nerve_skin')}catch(x){}
 skinDirty=true;tab='sum';mode='exam';ui();totop();msg(r.skipped?`Файл открыт. Непонятных значений пропущено: ${r.skipped}. Сверьте с бумагой.`:'Файл открыт.')}
$('sm_save').onclick=saveAll;for(const [b,f] of [['sm_open','sm_file'],['st_open','st_file']]){$(b).onclick=()=>$(f).click();$(f).onchange=openAll}
$('sm_new').onclick=anew;$('sm_print').onclick=()=>print();
