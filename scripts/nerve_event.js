// "What was it?" (increment 240). Pure functions, tested in node. v: answers by key of D.questions, age
function eventRead(D,v){
 const has=(k,x)=>Array.isArray(v[k])?v[k].includes(x):v[k]===x,any=(k,l)=>l.some(x=>has(k,x)),age=v.age===undefined||v.age===''?null:+v.age,child=age!==null&&age<18,label={};
 for(const [k,,,l] of D.questions)for(const [a,t] of l)label[k+'.'+a]=t;
 const given=Object.keys(label).filter(x=>{const [k,a]=x.split('.');return has(k,a)}),score={},why={};
 for(const e in D.weights){let s=0;const pro=[],con=[];for(const g of given){const w=D.weights[e][g]||0;s+=w;if(w>0)pro.push([w,label[g]]);if(w<0)con.push([w,label[g]])}
  const add=(w,t)=>{s+=w;(w>0?pro:con).push([w,t])};
  if(e==='carotid'&&age!==null){if(age<50)add(-2,'Возраст');else if(age>=60)add(1,'Возраст')}
  if(e==='heart'&&age>65&&has('aware','no')&&!has('before','warm'))add(1,'Возраст');
  if(e==='chills'&&!has('body','fever'))s-=3;
  score[e]=s;why[e]={pro:pro.sort((a,b)=>b[0]-a[0]).map(x=>x[1]),con:con.sort((a,b)=>a[0]-b[0]).map(x=>x[1])}}
 // a seizure with an acute cause, and a seizure that does not stop
 const base=score.big>=score.focal?'big':'focal',fit=score[base],cause=D.acute.filter(x=>has('body',x)),goes=any('now',['still','series','dazed']);
 const moved=any('move',['stiff','beat','freeze','jerk'])||has('after','fog')||has('signs','side');
 if(cause.length&&fit>=3&&moved){score.provoked=fit+(has('body','epi')?-.5:1.5);why.provoked={pro:[...cause.map(x=>label['body.'+x]),...why[base].pro],con:why[base].con}}
 if(goes&&(fit>=2||(has('now','dazed')&&!has('move','limp')&&!has('move','twitch')))){score.stuck=Math.max(fit,3)+2;const l=label['now.'+v.now];why.stuck={pro:[l,...why[base].pro.filter(x=>x!==l)],con:why[base].con}}
 const told=['aware','move','before','after','dur'].filter(k=>Array.isArray(v[k])?v[k].length:v[k]).length,rank=Object.keys(score).sort((a,b)=>score[b]-score[a]),top=score[rank[0]];
 const list=child||told<2||top<4?[]:rank.filter(e=>score[e]>=3&&score[e]>=top-4.5).slice(0,3).map(id=>({id,name:D.events[id],pro:why[id].pro,con:why[id].con,tell:D.tell[id],tests:D.tests[id],link:D.links[id]||''}));
 // what cannot wait
 const ambulance=[],today=[],out=has('aware','no'),odd=out||has('aware','part'),seiz=list.some(x=>['big','focal','provoked','stuck'].includes(x.id)),call=t=>{if(!ambulance.includes(t))ambulance.push(t)};
 if(has('now','still')||(has('dur','long')&&odd))call('Дольше 5 минут: вызывайте скорую, даже если раньше проходило само.');
 if(has('now','series'))call('Приступы подряд без прояснения: вызывайте скорую.');
 if(has('now','dazed'))call('Сознание не прояснилось: вызывайте скорую. Мозг может всё ещё быть в приступе.');
 if(has('after','deficit'))call('Слабость или нарушение речи после события: вызывайте скорую, как при инсульте. Не ждать, пока пройдёт.');
 if(list.some(x=>x.id==='carotid')||(has('before','rose')&&has('where','one')))call('Трясло одну руку или ногу, когда человек встал: вызывайте скорую, это может быть предвестник инсульта.');
 if(has('body','neck'))call('Сильная головная боль или шея не гнётся: вызывайте скорую.');
 if(has('body','fever')&&odd)call('Жар и нарушение сознания: вызывайте скорую.');
 if(odd&&any('before',['effort','chest']))call('Потеря сознания при нагрузке, с перебоями, болью в груди или одышкой: вызывайте скорую, причина может быть в сердце.');
 if(odd&&has('body','heart'))call('Потеря сознания при болезни сердца или внезапной смерти у родных: вызывайте скорую.');
 if(odd&&has('body','preg'))call('Беременность или недавние роды: вызывайте скорую.');
 if(has('body','sugar')&&(odd||any('now',['still','series','dazed'])||['shiver','rhythm','chaos'].includes(v.move)))call('Диабет: сразу измерьте сахар из пальца. Если он низкий или измерить нечем, вызывайте скорую.');
 if(has('body','head'))call('Удар головой или инсульт на этой неделе: вызывайте скорую.');
 if(has('body','arrest'))call('После остановки сердца: вызывайте скорую, нужна срочная ЭЭГ.');
 if((has('body','alcohol')||has('body','drug'))&&(odd||seiz))call('Отмена алкоголя, наркотик или лекарство могли вызвать это: вызывайте скорую.');
 if(has('signs','blue')&&odd)call('Человек синел: вызывайте скорую.');
 if(has('signs','hurt')&&odd)call('Сильный ушиб при потере сознания: вызывайте скорую.');
 if(seiz&&has('times','first'))call('Первый в жизни приступ: вызывайте скорую.');
 if(out&&any('before',['nothing','sleep'])&&any('move',['limp','twitch']))call('Потерял сознание сидя или лёжа, без предупреждения: вызывайте скорую, причина может быть в сердце.');
 if(out&&age>65&&!has('before','warm')&&!has('body','epi'))call('Потеря сознания без предупреждения после 65 лет: вызывайте скорую.');
 if(has('move','jerk')&&(any('body',['organ','drug'])))call('Новые вздрагивания при болезни почек или печени либо после лекарства: нужен врач сейчас. Если человек спутан, вызывайте скорую.');
 if(has('body','fever')&&!ambulance.length)today.push('Жар с дрожью: к врачу сегодня. Если станет вялым или спутанным, вызывайте скорую.');
 if(has('body','alcohol')&&!ambulance.length)today.push('Дрожь после отмены алкоголя: к врачу сегодня. Если появятся путаница, видения или приступ, вызывайте скорую.');
 if(list[0]?.id==='tremor'&&has('times','first')&&!ambulance.length)today.push('Дрожание появилось недавно: если внезапно, с одной стороны или с шаткостью, вызывайте скорую.');
 if(out&&!ambulance.length)today.push('После любой потери сознания нужна ЭКГ, в ближайшие дни.');
 const notes=[];
 if(child)notes.push('До 18 лет раздел события не называет: у детей свои причины и правила. Детская часть будет отдельно.');
 else if(!list.length)notes.push('Ответов мало или они не складываются в одну картину. Расспросите очевидца, попросите видео.');
 if(list.some(x=>x.id==='func'))notes.push('Эпилептический приступ этим не исключён: у части людей бывают и те и другие. Решает ЭЭГ с видео.');
 if(list.some(x=>x.id==='faint'||x.id==='heart'))notes.push('По рассказу простой обморок от сердечного надёжно не отличить: ЭКГ нужна всем.');
 if(list.some(x=>x.id==='big'||x.id==='focal'))notes.push('Обычная ЭЭГ между приступами часто без изменений: эпилепсию это не исключает.');
 if(has('signs','tip'))notes.push('Прикушенный кончик языка бывает при любом падении, он ничего не решает.');if(has('signs','wet'))notes.push('Упущенная моча бывает и при обмороке.');
 if(!notes.length)notes.push('По ответам это не диагноз. Решают врач и исследование.');
 return {ambulance,today,list,notes}}
// four recordings of one moment; seconds from -10 to 50, drawn by formulas
function eventTracks(kind){const N=1500,t=[],o={t,aware:[],eeg:[],ecg:[],emg:[]};let z=7,ph=0,mp=0;const rnd=()=>{z=(z*16807)%2147483647;return z/2147483647*2-1},S=(x,a,s)=>1/(1+Math.exp(-(x-a)/s)),on=(x,a,b,s=.5)=>S(x,a,s)*(1-S(x,b,s)),sin=(f,x)=>Math.sin(2*Math.PI*f*x),pls=(f,x,p=3)=>Math.max(0,sin(f,x))**p;
 const fits=kind==='big'||kind==='provoked'||kind==='stuck',fall=kind==='faint'||kind==='heart';
 for(let i=0;i<N;i++){const x=-10+60*i/(N-1),n=rnd(),al=.26*sin(1.3,x)+.05*n;t.push(+x.toFixed(2));let a=1,e=al,rate=.55,m=.05;
  if(fits){const end=kind==='stuck'?400:30;a=1-on(x,.5,400);e=al*(1-on(x,0,400))+on(x,0,12)*.5*sin(2.1,x)+on(x,12,end)*(1.5*pls(.55,x)-.45)+(kind==='stuck'?0:on(x,30,400)*.1*sin(.2,x));rate+=.55*on(x,1,48,3);m+=1.2*on(x,1,12)+2*on(x,12,kind==='stuck'?24:30)*pls(.55,x)}
  if(fall){a=1-on(x,2,13);e=al*(1-on(x,1,16))+(on(x,1,5)+on(x,11,16))*.6*sin(.6,x);rate*=kind==='heart'?1-on(x,-4,9,.2):1-.85*on(x,-5,8,.4);if(kind==='heart')rate+=.35*on(x,9.5,16);for(const c of [6,7.7,10])m+=1.9*on(x,c,c+.6,.06)}
  if(kind==='focal'){a=1-.5*on(x,8,34,2);e=al+on(x,0,34,2)*(.15+.022*Math.max(0,Math.min(34,x)))*sin(1.1-.012*Math.max(0,x),x);rate+=.25*on(x,4,40,3);m+=1.7*on(x,3,33)*pls(.6,x)}
  if(kind==='func'){a=1-.8*on(x,0,40);e=al+.08*n*on(x,0,40);rate+=.15*on(x,0,42,3);m+=on(x,0,40)*(.4+1.1*Math.abs(Math.sin(.23*x+Math.sin(.5*x))))*(.4+pls(.8+.1*Math.sin(.4*x),x,1))}
  if(kind==='tremor')m+=2*pls(.75,x,2);
  if(kind==='jerks')for(const c of [-6,1,5,14,22,25,37,46]){m+=2.6*on(x,c,c+.35,.05);e+=.75*on(x,c-.9,c-.45,.06)}
  if(kind==='chills'){rate+=.35;m+=.35+.8*Math.abs(Math.sin(.9*x)*Math.sin(.37*x+1))}
  if(kind==='carotid'){e=al*(1-.45*on(x,0,26,2))+on(x,1,26,2)*.28*sin(.35,x);m+=1.6*on(x,2,24)*pls(.7,x,2)}
  const was=Math.floor(ph);ph+=rate*60/N;o.aware.push(+a.toFixed(3));o.eeg.push(+e.toFixed(3));o.ecg.push(Math.floor(ph)>was?1:0);o.emg.push(+(m*rnd()).toFixed(3))}
 return o}
if(typeof module!=='undefined')module.exports={eventRead,eventTracks};
