// Reading of brainstem auditory evoked potentials (increment 206). Pure functions, tested in node.
// v: {"i|R":1.5,"iii|R":3.7,"v|R":5.6,"ai|R":.35,"av|R":.5,age,sex:'M'|'F',loud:'yes',cool:'yes',sudden:'yes'}; 0 means "no peak"
const enr=x=>x===''||x===undefined||x===null||isNaN(+x)?null:+x,ESD={L:'слева',R:'справа'};
function earRead(D,v){
 const g=(k,s)=>enr(v[k+'|'+s]),age=enr(v.age),notes=[],places=[],urgent=[],cells={},loud=v.loud==='yes',lim=(D.limits[v.sex]||D.limits.M)[age!==null&&age>=50?1:0];let skipped=false,odd=false;
 const adult=age!==null&&age>=18,calm=v.cool!=='yes';
 const add=(t,s,sure,refs)=>places.push({id:t+'|'+s,text:t,name:D.text[t][0]+' '+ESD[s],why:D.text[t][1],sure,refs});
 const E={};for(const s of 'LR'){const i=g('i',s),iii=g('iii',s),w=g('v',s),a={i,iii,v:w,any:[i,iii,w].some(x=>x!==null)};E[s]=a;
  const seq=[i,iii,w].filter(x=>x);a.wrong=seq.some((x,k)=>k&&x<=seq[k-1]);
  a.i_iii=i&&iii&&!a.wrong?iii-i:null;a.iii_v=iii&&w&&!a.wrong?w-iii:null;a.i_v=i&&w&&!a.wrong?w-i:null;
  for(const k of ['i','iii','v','i_iii','iii_v','i_v'])if(a[k]!==null){const abs=!k.includes('_');let st=a[k]===0||a[k]>lim[k]+1e-9?'bad':'ok';if(st==='bad'&&a[k]!==0&&(!adult||!calm||(abs&&!loud))){st='skip';skipped=true}cells[k+'|'+s]={v:a[k],lim:lim[k],state:st}}}
 const bad=(k,s)=>cells[k+'|'+s]?.state==='bad',n=['L','R'].filter(s=>E[s].any).length,enough=n>0;
 if(v.ill==='yes')urgent.push('Человеку плохо сейчас: вызывайте скорую, исследование подождёт.');
 if(v.sudden==='yes')urgent.push('Слух пропал внезапно: к врачу в тот же день. Если есть ещё головокружение, двоение, слабость или нарушена речь, вызывайте скорую.');
 if(enough&&!adult)notes.push(age===null?'Не указан возраст: без него нормы не выбрать.':'Нормы здесь для взрослых. Для ребёнка нужны нормы его возраста, поэтому вывода нет.');
 if(!calm)notes.push('Тело охлаждено: сигнал идёт медленнее и у здоровых. Повторите, когда человек согреется.');
 for(const s of 'LR')if(E[s].wrong){odd=true;notes.push(`Пики ${ESD[s]} стоят не по порядку: проверьте числа.`)}
 const alone1=['L','R'].every(s=>E[s].i&&E[s].iii===0&&E[s].v===0);
 if(adult&&calm){
  for(const s of 'LR'){const a=E[s];if(!a.any||a.wrong)continue;const br=['brainstem|'+s];
   if(a.i===0&&a.iii===0&&a.v===0){add('silent',s,false,[]);continue}
   if(a.i&&a.iii===0&&a.v===0){alone1?add('both',s,false,br):add('nerve',s,true,br);continue}
   if(a.i&&a.iii&&a.v===0){bad('i_iii',s)?add('both',s,true,br):add('upper',s,true,br);continue}
   const lo=bad('i_iii',s),up=bad('iii_v',s);
   if(lo&&up)add('both',s,true,br);else if(lo)add('nerve',s,true,br);else if(up)add('upper',s,true,br);
   else if(bad('i_v',s))add(a.iii?'both':'nerve',s,false,br);
   else if(a.i&&bad('i',s))add('ear',s,true,[]);
   else if(a.i&&a.i_iii!==null&&(cells['i|'+s]?.state==='skip'||(E[s==='L'?'R':'L'].i&&a.i-E[s==='L'?'R':'L'].i>=.3-1e-9))){add('ear',s,false,[]);if(!loud)notes.push('Громкость не подтверждена: первый пик опаздывает и тогда, когда щелчок просто тихий.')}
   else if(!a.i){if(bad('iii',s)||bad('v',s)||(a.i===0&&a.iii&&a.v&&(age<60||E[s==='L'?'R':'L'].i)))add('unclear',s,false,br);else notes.push(`Без первого пика ${ESD[s]} промежутки не измерить.`)}
   else if(bad('iii',s)||bad('v',s)){odd=true;notes.push(`Пики ${ESD[s]} немного поздние, но промежутки в норме: место это не называет.`)}
   const x=g('ai',s),y=g('av',s);if(x&&y!==null&&y>0&&y/x<D.ears.ratio&&!places.some(p=>p.id.endsWith('|'+s)))add('upper',s,false,br)}
  const l=E.L,r=E.R;if(l.v&&r.v&&!l.wrong&&!r.wrong&&Math.abs(l.v-r.v)>=D.ears.diff-1e-9){const s=l.v>r.v?'L':'R';if(!places.some(p=>p.id.endsWith('|'+s))){if(v.loud==='yes')add('nerve',s,false,['brainstem|'+s]);else{skipped=true}}}
 }
 if(skipped&&adult&&calm)notes.push('Не подтверждена громкость как в нормах (80 дБ над порогом слуха): поздние пики не учтены, промежутки учтены.');
 const full=['L','R'].filter(s=>E[s].i_iii!==null&&E[s].iii_v!==null).length,normal0=v.sudden!=='yes'&&v.ill!=='yes'&&adult&&calm&&!places.length&&!skipped&&!odd&&full>0&&full===n;
 if(enough&&adult&&calm&&!places.length&&!odd&&full<n)notes.push('Мало чисел для вывода: нужны первый, третий и пятый пики.');
 if(enough&&!D.limits[v.sex])notes.push('Пол не указан: взяты более широкие пределы, мужские.');
 if(n===1)notes.push('Измерено одно ухо: для сравнения нужно второе.');
 const normal=normal0&&v.ill==='no';if(normal0&&!v.ill)notes.push('Числа спокойные, но не отмечено, как человек чувствует себя сейчас. Ответьте на этот вопрос.');
 if(normal)notes.push('Измеренное в норме. Это не исключает маленькую опухоль слухового нерва, поражение в стороне от слухового пути и болезни коры.');
 return {cells,places,notes:[...new Set(notes)],urgent,enough,skipped,odd,normal,ear:E}}
// five peaks for the drawing: the second and the fourth are put between the measured ones
function earPeaks(D,v,s){const g=k=>enr(v[k+'|'+s]),i=g('i'),c=g('iii'),w=g('v'),a=g('ai')??.35,b=g('av')??.5,out=[];if(i)out.push({n:'I',t:i,a});if(i&&c)out.push({n:'II',t:i+(c-i)*.52,a:a*.55});if(c)out.push({n:'III',t:c,a:(a+b)/2*.9});if(c&&w)out.push({n:'IV',t:c+(w-c)*.68,a:b*.7});if(w)out.push({n:'V',t:w,a:b});return out}
if(typeof module!=='undefined')module.exports={earRead,earPeaks};
