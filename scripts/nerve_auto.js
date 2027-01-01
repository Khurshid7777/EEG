// Reading of pulse, pressure and sweat (increment 214). Pure function, tested in node.
// v: {age,sex, s0,d0,h0 lying; s1.. s3.. s10.. standing at 1, 3, 10 min; ei, vr, r30; "foot|L".. "hand|R"; rhythm,pills,dry,bleed,ill,preg:'yes'|'no', faint:'stand'|'bad'}
const unr=x=>x===''||x===undefined||x===null||isNaN(+x)?null:+x;
function autoRead(D,v){
 const g=k=>unr(v[k]),age=g('age'),places=[],notes=[],urgent=[],cells={},adult=age!==null&&age>=18,rhythm=v.rhythm!=='no',known=v.rhythm==='yes'&&v.pills==='no'&&(age===null||age>=18),dry=v.dry==='yes'||v.bleed==='yes';let odd=false;
 const put=(id,sure,refs)=>places.push({id,text:id,name:D.text[id][0],why:D.text[id][1],sure,refs:refs||[]});
 if(v.faint==='bad')urgent.push('Обморок при нагрузке, лёжа, с болью в груди, одышкой или после перебоев сердца: вызывайте скорую, причина может быть в сердце.');
 if(v.ill==='yes')urgent.push('Человеку плохо сейчас: вызывайте скорую, пробы подождут.');
 if(v.bleed==='yes')urgent.push('Признаки кровотечения: вызывайте скорую. Вставать для пробы нельзя.');
 // lying and standing
 const at=t=>{const s=g('s'+t),d=g('d'+t),h=g('h'+t);if(s!==null&&d!==null&&s<=d){odd=true;notes.push(`Проверьте давление ${t?`на ${t}-й минуте`:'лёжа'}: верхнее должно быть больше нижнего.`);return {h}}return {s,d,h}},L=at(0),U={1:at(1),3:at(3),10:at(10)};
 // the numbers themselves, before any comparison
 const low0=L.s!=null&&L.s<90,pulses=[L.h,U[1].h,U[3].h,U[10].h].filter(x=>x!=null),crawl=pulses.some(x=>x<40),sink=[1,3,10].some(t=>U[t].s!=null&&U[t].s<80);
 if(low0||crawl||L.h>130)urgent.push('Опасные числа в покое: давление ниже 90, пульс реже 40 или чаще 130. Покажите человека врачу сейчас; если ему плохо, вызывайте скорую.');
 if(L.s>=180||L.d>=120)urgent.push('Очень высокое давление: при головной боли, боли в груди, слабости или нарушении зрения вызывайте скорую, без жалоб к врачу в тот же день.');
 if(v.preg==='yes'&&(L.s>=140||L.d>=90))urgent.push('Высокое давление при беременности: к врачу в тот же день. При головной боли, мушках перед глазами или боли в животе вызывайте скорую.');
 if([1,3,10].some(t=>U[t].h>130&&(f0(t)||dry)))urgent.push('Стоя пульс чаще 130, а давление падает или потеряна жидкость: нужна срочная помощь.');
 if(sink)urgent.push('Стоя давление ниже 80: человека сразу уложить и показать врачу.');
 function f0(t){const u=U[t];return (L.s!=null&&u.s!=null&&L.s-u.s>=20)||(L.d!=null&&u.d!=null&&L.d-u.d>=10)}
 const high=L.s>=140||L.d>=90,lim=high?30:20,falls=t=>{const u=U[t],a=L.s!=null&&u.s!=null?L.s-u.s:null,b=L.d!=null&&u.d!=null?L.d-u.d:null;return a===null&&b===null?null:{a,b,full:a!==null&&b!==null,bad:a>=lim||(b!==null&&b>=10)}},f={1:falls(1),3:falls(3),10:falls(10)};
 const rise=t=>L.h!=null&&U[t].h!=null?U[t].h-L.h:null;
 for(const t of [1,3,10])cells[t]={fall:f[t],rise:rise(t)};
 // what the third minute shows decides; the first one alone only when there is no third
 const third=!!f[3]&&(f[3].bad||f[3].full),when=third?(f[3].bad?3:0):f[1]?.bad?1:!f[3]&&f[10]?.bad?10:0;let oh='';
 if(when){const q=f[when],r=rise(when),k=rhythm&&q.a>=lim&&r!==null?r/q.a:null;cells.ratio=k;
  if(!rhythm){oh='drop';notes.push('Сердечный ритм неправильный: по отклику пульса причину не различить.')}
  else if(when===10){oh='drop';cells.ratio=null;notes.push('Отклик пульса проверяли на 3-й минуте, по одной 10-й причину не различить.')}
  else if(k===null){oh='drop';notes.push(q.a>=lim?'Не хватает пульса лёжа или стоя: без него причину не различить.':'Упало только нижнее давление: отклик пульса тут не считают.')}
  else oh=k<D.ratio?'release':'fluid';
  if(oh==='release'&&dry)notes.push('Есть потеря жидкости или крови: сначала восполняют её, потом проверяют нервы.');
  if(when!==3)notes.push('Измерьте ещё на 3-й минуте верхнее и нижнее: падение должно держаться.');
  if(high)notes.push('Лёжа давление высокое, поэтому предел падения взят больше: 30.')}
 else if(f[10]?.bad)oh='late';
 else if(f[1]?.bad&&third)notes.push('На 1-й минуте давление упало, к 3-й вернулось. Короткий провал бывает и у здоровых, особенно если встать резко.');
 // a racing pulse
 const need=age!==null&&age>=12&&age<20?40:30,tall=[1,3,10].filter(t=>rise(t)!==null&&rise(t)>=need);let race=false;
 const held=tall.filter(t=>t!==1||!f[1]?.bad);if(!oh&&held.length&&(age===null||age>=12)&&rhythm&&third){if(held.length>1||held[0]!==1)race=true;else notes.push('Пульс вырос только на 1-й минуте: смотрят, держится ли он до 10-й.')}
 // pulse on breathing and straining
 let vag=[];const lm=D.limits[v.sex]||Object.fromEntries(['ei','vr'].map(k=>[k,D.limits.M[k].map((x,i)=>Math.min(x,D.limits.F[k][i]))])),band=adult?D.ages.findIndex(x=>age<=x):-1;let skipped=false;
 for(const k of ['ei','vr','r30']){const x=g(k);if(x===null)continue;if(x<(k==='r30'?.7:1)){odd=true;cells[k]={v:x,state:'skip'};notes.push('Проверьте отношение пульса: самый частый делят на самый редкий, меньше единицы не бывает.');continue}
  const l=k==='r30'?1:band>=0?lm[k][band]:null,skip=!rhythm||!adult;if(skip)skipped=true;const low=k==='r30'?x<=1:l!==null&&x<l-1e-9;cells[k]={v:x,lim:k==='r30'?1.04:l,state:skip?'skip':low?'bad':'ok'};if(!skip&&low)vag.push(k);if(!skip&&k==='r30'&&x>1&&x<1.04)notes.push('Отношение 30:15 на границе: само по себе ничего не доказывает.')}
 if(skipped)notes.push(!rhythm?'При неправильном ритме пробы с дыханием и натуживанием не оценивают.':age===null?'Не указан возраст: без него нормы пульса не выбрать.':'Нормы пульса здесь для взрослых.');
 if(!rhythm&&!skipped)notes.push('Ритм сердца неправильный: отклик пульса не оценивают, по этим числам норму не назвать.');
 if(vag.length&&v.pills!=='no')notes.push('Лекарства, которые замедляют сердце, меняют эти пробы: спросите, что человек принимает.');
 // sweat
 const sw={};for(const p of ['foot','hand'])for(const s of 'LR'){const x=g(p+'|'+s);if(x===null)continue;const st=x<D.sweat[p][1]?'low':x<D.sweat[p][0]?'less':'ok';sw[p+s]=st;cells[p+'|'+s]={v:x,lim:D.sweat[p][0],state:st==='ok'?'ok':'bad',deep:st==='low'}}
 const pair=p=>['L','R'].every(s=>sw[p+s]&&sw[p+s]!=='ok'),odd1=['foot','hand'].filter(p=>!pair(p)&&['L','R'].some(s=>sw[p+s]&&sw[p+s]!=='ok')),single=odd1.filter(p=>sw[p+'L']&&sw[p+'R']);if(odd1.length>single.length)notes.push('Пот снижен, но вторая сторона не измерена: измерьте обе.');
 const sweat=pair('foot')||pair('hand');if(single.length)notes.push('Пот снижен только с одной стороны: проверьте кожу и контакт, повторите. Болезнь тонких волокон обычно задевает обе стороны.');
 const nerves=[oh==='release',vag.length>0,sweat].filter(Boolean).length;
 if(nerves>1)put('wide',known&&!dry&&!crawl&&(nerves===3||(oh==='release'&&vag.length>1)),['small','poly']);
 if(oh)put(oh,oh!=='drop'&&oh!=='late'&&known&&!crawl&&!(oh==='release'&&dry));if(race)put('race',!dry&&v.pills==='no');
 if(vag.length)put('vagal',vag.length>1&&known,['small','poly']);if(sweat)put('sweat',pair('foot')&&sw.footL==='low'&&sw.footR==='low',['small','poly']);
 if(oh==='release'&&v.pills==='yes')notes.push('Таблетки от давления и для сердца дают такую же картину.');else if(oh==='release'&&(!v.pills||!v.rhythm))notes.push('Не указаны ритм сердца или лекарства: таблетки от давления и для сердца дают такую же картину.');
 if(oh==='release'&&crawl)notes.push('Пульс очень редкий: причина падения может быть в самом сердце.');
 const edge=[1,3,10].map(t=>f[t]?.a).filter(x=>high&&x>=20&&x<30);if(edge.length&&!oh)notes.push(`Верхнее упало на ${Math.max(...edge)}. Лёжа давление высокое, тогда берут предел 30, поэтому результат пограничный.`);
 if(v.faint==='stand'&&!oh)notes.push('Обморок эти числа не объясняют: причину ищет врач, даже если сегодня всё спокойно.');
 if(v.pills==='yes'&&!oh&&!race)notes.push('Таблетки для сердца могут скрыть рост пульса, а от давления вызвать его падение.');
 if(dry&&!places.length)notes.push('Есть потеря жидкости или малокровие: повторите пробы, когда это пройдёт.');
 if(!race&&!oh&&need===40&&[3,10].some(t=>rise(t)>=30&&rise(t)<40))notes.push('Пульс вырос на 30–39: для подростка это ещё не много, но близко к границе.')
 if((g('s0')!==null||g('s1')!==null)&&!third&&!odd&&!when)notes.push('Для вывода о давлении нужны верхнее и нижнее лёжа и на 3-й минуте стоя.');
 const enough=Object.keys(cells).some(k=>!['1','3','10','ratio'].includes(k))||[1,3,10].some(t=>f[t]),normal0=!places.length&&!odd&&!skipped&&!odd1.length&&!!f[3]?.full&&rise(3)!==null&&!urgent.length&&rhythm&&![1,10].some(t=>f[t]?.bad)&&!edge.length&&v.faint!=='stand'&&v.pills!=='yes'&&!dry,normal=normal0&&v.ill==='no';
 if(normal0&&!v.ill)notes.push('Числа спокойные, но не отмечено, как человек чувствует себя сейчас. Ответьте на этот вопрос.');
 if(normal)notes.push('Измеренное в норме. Это не исключает болезнь тонких волокон: пробы пульса и давления находят её редко.');
 return {places,notes:[...new Set(notes)],urgent,cells,enough,normal,odd,high}}
if(typeof module!=='undefined')module.exports={autoRead};
