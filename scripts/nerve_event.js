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
 const base=score.big>=score.focal?'big':'focal',fit=score[base],cause=D.acute.filter(x=>has('body',x)),quiver=has('aware','yes')&&any('move',['rhythm','shiver','jerk']),still=any('now',['still','series'])&&!quiver,goes=still||has('now','dazed');
 const moved=any('move',['stiff','beat','freeze','jerk'])||has('after','fog')||has('signs','side');
 const lowsugar=has('body','sugar')&&(any('aware',['part','no'])||has('now','dazed')||goes)&&!any('before',['effort']);if(cause.length&&fit>=3&&moved){score.provoked=fit+(has('body','epi')?-.5:1.5);why.provoked={pro:[...cause.map(x=>label['body.'+x]),...why[base].pro],con:why[base].con}}
 if(goes&&(still||fit>=2||(has('now','dazed')&&!has('move','limp')&&!has('move','twitch')))){score.stuck=Math.max(fit,3)+2;const l=label['now.'+v.now];why.stuck={pro:[l,...why[base].pro.filter(x=>x!==l)],con:why[base].con}}
 if(still)score.stuck=Math.max(...Object.values(score))+1;                 // shaking now: a seizure until an EEG says otherwise
 const fixed=has('move','beat')&&any('dur',['always','long'])&&!has('times','before');       // one part that keeps twitching, new
 if(fixed){score.focal=Math.max(...Object.values(score))+1;why.focal.con=why.focal.con.filter(x=>x!==label['dur.always'])}
 if(lowsugar){score.provoked=Math.max(...Object.values(score))+1;const l=label['body.sugar'];why.provoked=why.provoked?.pro.includes(l)?{pro:[l,...why.provoked.pro.filter(x=>x!==l)],con:why.provoked.con}:{pro:[l,...['now.dazed','aware.part','aware.no','before.warm'].filter(x=>given.includes(x)).map(x=>label[x])],con:[]}}
 const told=['aware','move','before','after','dur'].filter(k=>Array.isArray(v[k])?v[k].length:v[k]).length,rank=Object.keys(score).sort((a,b)=>score[b]-score[a]),rankTop=score[rank[0]],top=rankTop;
 const list=child||(told<2&&!still)||rankTop<4?[]:rank.filter(e=>score[e]>=3&&score[e]>=top-4.5).slice(0,3).map(id=>({id,name:D.events[id],pro:why[id].pro,con:why[id].con,tell:D.tell[id],tests:D.tests[id]+(id==='tremor'&&age!==null&&age<40?' До 40 лет проверяют ещё и медь в крови и моче.':''),link:D.links[id]||''}));
 // what cannot wait
 const ambulance=[],today=[],out=has('aware','no'),odd=out||has('aware','part'),seiz=list.some(x=>['big','focal','provoked','stuck'].includes(x.id)),call=t=>{if(!ambulance.includes(t))ambulance.push(t)};
 if(has('body','sugar')&&(odd||has('now','dazed')||still||['shiver','rhythm','chaos'].includes(v.move)))call('Диабет: может быть низкий сахар. Сразу измерьте сахар из пальца и вызывайте скорую.');
 const fits=any('move',['stiff','twitch','chaos','freeze','beat','jerk']);
 if(child&&(out||has('aware','part')||fits||goes||any('after',['fog','deficit'])))call('Судороги или потеря сознания у ребёнка: вызывайте скорую.');
 if(still||(has('dur','long')&&!quiver&&!(has('aware','yes')&&!v.move)))call('Дольше 5 минут: вызывайте скорую, даже если раньше проходило само.');
 if(has('now','series'))call('Приступы подряд без прояснения: вызывайте скорую.');
 if(has('now','dazed'))call('Сознание не прояснилось: вызывайте скорую. Мозг может всё ещё быть в приступе.');
 if(has('after','deficit'))call('Слабость или нарушение речи после события: это может быть инсульт. Вызывайте скорую, не ждите, пока пройдёт.');
 if(list.some(x=>x.id==='carotid')||(has('before','rose')&&has('where','one')))call((has('before','rose')?'Трясло одну руку или ногу, когда человек встал':'Трясло одну руку или ногу')+': вызывайте скорую, это может быть предвестник инсульта.');
 if(has('body','neck'))call('Сильная головная боль или шея не гнётся: вызывайте скорую. Это может быть кровоизлияние или менингит.');
 if(has('body','fever')&&odd)call('Жар и нарушение сознания: вызывайте скорую.');
 if(odd&&any('before',['effort','chest']))call('Потеря сознания при нагрузке, с перебоями, болью в груди или одышкой: вызывайте скорую, причина может быть в сердце.');
 if(odd&&has('body','heart'))call('Потеря сознания при болезни сердца или внезапной смерти у родных: вызывайте скорую.');
 if(odd&&has('body','preg'))call('Беременность или недавние роды: вызывайте скорую и сразу измерьте давление. Это может быть эклампсия.');
 if(has('body','head'))call('Удар головой или инсульт на этой неделе: вызывайте скорую.');
 if(has('body','arrest'))call('После остановки сердца: вызывайте скорую, нужна срочная ЭЭГ.');
 if((has('body','alcohol')||has('body','drug'))&&(odd||seiz))call('Отмена алкоголя, наркотик или лекарство могли вызвать это: вызывайте скорую.');
 if(has('signs','blue'))call('Человек синел: вызывайте скорую.');
 if(has('signs','hurt')&&odd)call('Сильный ушиб при потере сознания: вызывайте скорую.');
 if(fixed)call('Дёргается одна часть тела и не перестаёт: вызывайте скорую. Это может быть приступ или инсульт.');
 if(has('times','first')&&any('move',['rhythm','beat'])&&has('where','one'))call('Новая дрожь или подёргивания с одной стороны: вызывайте скорую, особенно если изменилась речь или человек шатается. Это может быть инсульт.');
 if(has('after','fog')&&!has('times','before')&&!has('body','epi'))call('Спутан много минут после события: вызывайте скорую, если это впервые или неизвестно, бывало ли раньше.');
 if((seiz||has('move','stiff'))&&has('times','first'))call('Первый в жизни приступ: вызывайте скорую.');
 if(out&&!any('before',['pain','warm','stand','rose','strain'])&&any('before',['nothing','sleep'])&&any('move',['limp','twitch']))call('Потерял сознание сидя или лёжа, без предупреждения: вызывайте скорую, причина может быть в сердце.');
 if(out&&age>65&&!has('before','warm')&&!has('body','epi'))call('Потеря сознания без предупреждения после 65 лет: вызывайте скорую.');
 if(has('move','jerk')&&(any('body',['organ','drug'])))call('Новые вздрагивания при болезни почек или печени либо после лекарства: нужен врач сейчас. Если человек спутан, вызывайте скорую.');
 if(has('body','sugar')&&!ambulance.length)today.push('Диабет: измерьте сахар сейчас, при низком вызывайте скорую.');
 if(has('body','fever')&&!ambulance.length)today.push('Жар с дрожью: к врачу сегодня. Если станет вялым, спутанным или начнёт часто дышать, вызывайте скорую.');
 if(has('body','alcohol')&&!ambulance.length)today.push('Дрожь после отмены алкоголя: к врачу сегодня. Если появятся путаница, видения или приступ, вызывайте скорую.');
 if(list[0]?.id==='tremor'&&has('times','first')&&!ambulance.length)today.push('Дрожание появилось недавно: если внезапно, с одной стороны или с шаткостью, вызывайте скорую.');
 if(out&&!ambulance.length)today.push('После любой потери сознания нужна ЭКГ, в ближайшие дни.');
 const notes=[];
 if(child)notes.push('До 18 лет выберите «Ребёнок»: у детей свои вопросы и правила.');
 else if(!list.length)notes.push('Ответов мало или они не складываются в одну картину. Расспросите очевидца, попросите видео.');
 if(list.some(x=>x.id==='func'))notes.push((goes?'Пока трясёт или нет ясности, до ЭЭГ это считают эпилептическим приступом. ':'')+'Эпилептический приступ этим не исключён: у части людей бывают и те и другие. Решает ЭЭГ с видео.');
 if(list.some(x=>x.id==='faint'||x.id==='heart'))notes.push('По рассказу простой обморок от сердечного надёжно не отличить: ЭКГ нужна всем.');
 if(list.some(x=>x.id==='big'||x.id==='focal'))notes.push('Обычная ЭЭГ между приступами часто без изменений: эпилепсию это не исключает.');
 if(list.some(x=>x.id==='carotid'))notes.push('Очаговый приступ по рассказу от нехватки крови не отличить: проверяют оба.');
 if(list[0]?.id==='tremor'&&v.when&&v.when!=='any')notes.push({rest:'Дрожит в покое: чаще ищут паркинсонизм.',hold:'Дрожит, когда держит: чаще это эссенциальное дрожание, но так же дрожат от лекарств и щитовидной железы.',reach:'Дрожит у самой цели: ищут болезнь мозжечка.'}[v.when]);
 if(has('signs','tip'))notes.push('Прикушенный кончик языка бывает при любом падении, он ничего не решает.');if(has('signs','wet'))notes.push('Упущенная моча бывает и при обмороке.');
 if(!notes.length)notes.push('По ответам это не диагноз. Решают врач и исследование.');
 return {ambulance,today,list,notes}}
// children (increment 242): only what cannot wait; the event is never named. red: an ambulance or the hospital today; soon: a physician
// A milder answer needs it to be stated that all is over, how long it lasted and that the child came round: a missing answer never softens.
function kidRead(v){const has=(k,x)=>Array.isArray(v[k])?v[k].includes(x):v[k]===x,any=(k,l)=>l.some(x=>has(k,x)),red=[],soon=[],R=t=>{if(!red.includes(t))red.push(t)},S=t=>{if(!soon.includes(t))soon.push(t)};
 const fever=has('body','fever'),loss=any('aware',['no','part']),yes=has('aware','yes'),baby=any('age',['new','inf']),eyes=has('signs','eyes'),one=has('move','one')||(eyes&&!has('move','freeze')),blue=has('signs','blue'),pale=has('signs','pale'),chill=has('move','shiver')&&yes&&!blue;
 const hard=any('move',['stiff','one','limp'])||(loss&&!has('move','freeze'))||has('after','nap')||one;
 const ended=has('now','well')&&any('after',['clear','nap'])&&any('dur',['sec','min'])&&!any('body',['sick','poison','head','regress','sugar','heart']),quick=ended&&has('dur','sec')&&has('after','clear');
 const usual=ended&&has('body','epi')&&has('times','before')&&!fever&&!baby&&!has('before','effort');                        // his usual seizure, the physician knows
 const again=ended&&fever&&has('age','tod')&&has('body','febrile')&&has('times','before')&&!one&&!blue;                       // febrile seizures the physician knows
 const cried=quick&&!fever&&any('before',['cry','hit'])&&has('age','tod')&&any('times',['before','unseen'])&&!one&&!any('move',['nod','freeze']);
 const stood=quick&&!fever&&any('before',['stand','needle'])&&!has('before','effort')&&any('age',['kid','teen'])&&!one&&!has('move','stiff')&&!blue;
 const stare=has('move','freeze')&&any('age',['tod','kid','teen'])&&!fever&&!any('now',['still','dazed','ill'])&&!any('dur',['min','long'])&&!any('after',['nap','fog','weak'])&&!blue&&!pale&&!any('body',['sugar','heart','head','poison','sick','regress'])&&!has('before','effort');
 const dozing=has('move','jerk')&&has('before','sleep')&&!any('before',['wake','effort'])&&!fever&&!any('now',['still','dazed','ill'])&&!any('signs',['blue','pale','eyes','unheld'])&&!any('after',['nap','fog','weak'])&&!any('body',['head','sick','poison','regress','sugar','heart']);
 if(has('now','still')&&!chill)R('Трясёт или без сознания прямо сейчас: вызывайте скорую.');
 if(baby&&has('now','ill'))R('Малыш до 6 месяцев вялый или плохо ест: вызывайте скорую. Так бывает при низком сахаре и инфекции.');
 if(has('dur','long')&&!chill)R('Дольше 5 минут: вызывайте скорую, даже если раньше проходило само.');
 if(has('now','dazed'))R('Ребёнок остаётся вялым или не узнаёт: вызывайте скорую.');else if(has('after','fog'))R('Был вялым дольше часа: вызывайте скорую.');
 if(has('after','weak'))R('Ослабла рука, нога или половина лица: вызывайте скорую.');
 if(has('body','sick'))R('Шея не гнётся, выбух родничок, сыпь не бледнеет или сильная рвота: вызывайте скорую. Это может быть менингит или давление внутри головы.');
 if(has('body','poison'))R('Мог проглотить лекарство или яд: вызывайте скорую, даже если сейчас ему хорошо. Упаковку сохраните.');
 if(has('body','head')&&(baby||v.move||loss||blue||pale||eyes||any('now',['ill','dazed','often'])))R('После удара головой: вызывайте скорую.');
 if(has('before','hit')&&(baby||has('now','ill')))R('Ушибся, и это малыш до 6 месяцев или он выглядит больным: вызывайте скорую.');
 if(has('body','sugar')&&(loss||v.move||pale||any('now',['still','dazed','ill'])))R('Диабет: может быть низкий сахар. Сразу измерьте сахар и вызывайте скорую.');
 if(fever&&baby)R('Жар у малыша до 6 месяцев: вызывайте скорую.');
 if(fever&&has('now','ill'))R('Жар, и ребёнок выглядит больным: вызывайте скорую.');
 if(has('times','day')&&(hard||has('move','nod')||fever))R('Второй раз за сутки: вызывайте скорую.');
 if(fever&&(hard||blue||has('move','freeze')||has('move','nod'))&&!again&&!(chill&&!hard))R(one?'Судороги при жаре с одной стороны или глаза увело: вызывайте скорую.':'Судороги, посинение или потеря сознания при жаре: вызывайте скорую.');
 if(has('move','nod')&&!any('age',['kid','teen']))R('Серии кивков или сгибаний у малыша: в больницу сегодня же, снимите видео.');
 if(has('body','regress')&&(baby||v.move))R('Малыш теряет умения: в больницу сегодня же.');
 if(has('move','jerk')&&baby&&!dozing)R('Вздрагивания наяву у малыша до 6 месяцев: в больницу сегодня же, снимите видео.');
 if(has('age','new')&&(hard||any('move',['nod','freeze'])||blue||pale||any('dur',['min','long'])))R('Судороги, посинение, бледность или замирание у новорождённого: вызывайте скорую.');
 if(has('age','inf')&&(pale||has('move','freeze')))R('Побледнел или замер малыш до 6 месяцев: вызывайте скорую.');
 if(has('signs','unheld')&&(!any('age',['kid','teen'])||!yes))R('Дрожь не прекращается, если придержать: вызывайте скорую, это может быть приступ.');
 if((loss||any('move',['stiff','limp','one'])||blue||pale)&&has('before','effort'))R('Приступ или потеря сознания при беге, спорте или в воде: вызывайте скорую, причина может быть в сердце.');
 if(has('body','heart')&&(loss||any('move',['limp','stiff','freeze'])||pale||blue||any('before',['effort','touch'])))R('Болезнь сердца или внезапная смерть у родных: вызывайте скорую.');
 if(!red.length&&(hard||blue)&&!usual&&!again&&!cried&&!stood)R(any('before',['cry','hit'])&&has('age','tod')&&!fever?'Ребёнок перестал дышать или обмяк: вызывайте скорую, даже если всё прошло.':'Судороги, посинение или потеря сознания у ребёнка: вызывайте скорую.');
 if(!red.length){
  if(again)S('Судороги при жаре, о которых врач знает: покажите ребёнка врачу сегодня, найти причину жара. Повтор за сутки, дольше 5 минут или вялость: вызывайте скорую.');
  else if(fever)S('Жар: к врачу сегодня, найти причину. Если станет вялым, появится сыпь или судороги, вызывайте скорую.');
  if(cried)S('Такое после плача или ушиба: покажите врачу в ближайшие дни, нужны осмотр, ЭКГ и анализ на железо. Если не задышал за минуту или случилось без причины, вызывайте скорую.');
  if(stood)S('После потери сознания нужна ЭКГ в ближайшие дни. Если это случится при беге, лёжа или без предупреждения, вызывайте скорую.');
  if(has('move','freeze')&&(!stare||eyes))S('Замер, и глаза увело или данных мало: к врачу сегодня.');
  else if(stare)S('Замирания: к неврологу и на ЭЭГ в ближайшие недели. Не отпускайте одного в воду и на дорогу. Если замрёт дольше 5 минут, вызывайте скорую.');
  if(usual)S('Сообщите врачу, который ведёт ребёнка. Дольше 5 минут, подряд или не приходит в себя: вызывайте скорую.');
  if(has('move','tremble')||(has('move','shiver')&&!fever))S(any('age',['kid','teen'])?'Дрожь: покажите врачу на этой неделе. Если появилась внезапно или с одной стороны, вызывайте скорую.':'Дрожь у малыша: покажите врачу сегодня, проверяют сахар и кальций. Если не прекращается при удержании или малыш вялый, вызывайте скорую.');
  if(has('move','jerk'))S(dozing?'Вздрагивания при засыпании и во сне: снимите видео и покажите врачу. Если идут сериями или бывают наяву, в больницу сегодня же.':any('age',['kid','teen'])?'Вздрагивания наяву: к неврологу и на ЭЭГ на этой неделе. Если будет приступ с потерей сознания, вызывайте скорую.':'Вздрагивания наяву у малыша: к врачу сегодня, снимите видео.');
  if(has('move','nod'))S('Серии кивков: к неврологу на этой неделе, снимите видео.');
  if(has('body','regress'))S('Ребёнок теряет умения: к врачу на этой неделе.');if(has('now','ill')||any('before',['hit'])&&!cried)S(has('now','ill')?'Ребёнок выглядит больным: к врачу сегодня.':'После ушиба покажите ребёнка врачу сегодня, если появились рвота, сонливость или головная боль, вызывайте скорую.');
  if(has('body','sugar'))S('Диабет: измерьте сахар сейчас.');if(has('body','head'))S('После удара головой покажите ребёнка врачу сегодня.');if(has('body','heart'))S('Болезнь сердца или внезапная смерть у родных: нужна ЭКГ в ближайшие дни.');
  if(has('times','day')&&!stare&&!dozing)S('Второй раз за сутки: к врачу сегодня.');else if(has('times','unseen'))S('Бывало раньше, а врач не знает: запишитесь к врачу на этой неделе.')}
 return {red,soon}}
// four recordings of one moment; seconds from -10 to 50, drawn by formulas
function eventTracks(kind){const N=1500,t=[],o={t,aware:[],eeg:[],bp:[],ecg:[],emg:[]};let z=7,ph=0,mp=0;const rnd=()=>{z=(z*16807)%2147483647;return z/2147483647*2-1},S=(x,a,s)=>1/(1+Math.exp(-(x-a)/s)),on=(x,a,b,s=.5)=>S(x,a,s)*(1-S(x,b,s)),sin=(f,x)=>Math.sin(2*Math.PI*f*x),pls=(f,x,p=3)=>Math.max(0,sin(f,x))**p;
 const slow=x=>kind==='stuck'?pls(.55,x):Math.max(0,Math.sin(2*Math.PI*11*(1-Math.exp(-(x-12)/14))))**3;      // jolts come more and more rarely
 const fits=kind==='big'||kind==='provoked'||kind==='stuck',fall=kind==='faint'||kind==='heart';
 for(let i=0;i<N;i++){const x=-10+60*i/(N-1),n=rnd(),al=.26*sin(1.3,x)+.05*n;t.push(+x.toFixed(2));let a=1,e=al,rate=.55,m=.05,bp=1;
  if(fits){const end=kind==='stuck'?400:30;a=1-on(x,.5,400);e=al*(1-on(x,0,400))+on(x,0,12)*.5*sin(2.1,x)+on(x,12,end)*(1.5*slow(x)-.45)+(kind==='stuck'?0:on(x,30,400)*.1*sin(.2,x));rate+=.55*on(x,1,48,3);m+=1.2*on(x,1,12)+2*on(x,12,kind==='stuck'?24:30)*slow(x);bp+=.3*on(x,1,45,3)}
  if(fall){a=1-on(x,2,13);e=al*(1-on(x,1,16))+(on(x,1,5)+on(x,11,16))*.6*sin(.6,x);rate*=kind==='heart'?1-on(x,-4,9,.2):1-.6*on(x,-3,9,.6);bp=1-.75*on(x,kind==='heart'?-3.5:-5,8,1);if(kind==='heart')rate+=.35*on(x,9.5,16);for(const c of [6,7.7,10])m+=1.9*on(x,c,c+.6,.06)}
  if(kind==='focal'){a=1-.5*on(x,8,34,2);e=al+on(x,0,34,2)*(.15+.022*Math.max(0,Math.min(34,x)))*sin(1.1-.012*Math.max(0,x),x);rate+=.25*on(x,4,40,3);m+=1.7*on(x,3,33)*pls(.6,x)}
  if(kind==='func'){a=1-.8*on(x,0,40);e=al+.16*n*on(x,0,40);rate+=.15*on(x,0,42,3);m+=on(x,0,40)*(.4+1.1*Math.abs(Math.sin(.23*x+Math.sin(.5*x))))*(.4+pls(.8+.1*Math.sin(.4*x),x,1))}
  if(kind==='tremor')m+=2*pls(.75,x,2);
  if(kind==='jerks')for(const c of [-6,1,5,14,22,25,37,46]){m+=2.6*on(x,c,c+.35,.05);e+=.5*on(x,c-.9,c-.45,.06)}
  if(kind==='chills'){rate+=.35;m+=.35+.8*Math.abs(Math.sin(.9*x)*Math.sin(.37*x+1))}
  if(kind==='carotid'){e=al*(1-.45*on(x,0,26,2))+on(x,1,26,2)*.28*sin(.35,x);m+=1.6*on(x,2,24)*pls(.7,x,2);bp=1-.55*on(x,-4,26,2)}
  if(kind==='absence'){const q=on(x,0,10,.15);a=1-q;e=al*(1-q)+q*(1.1*pls(.9,x,8)-.45*Math.max(0,-sin(.9,x)))}
  if(kind==='spasm')for(let c=0;c<42;c+=6){m+=1.6*on(x,c,c+1.1,.12);e+=on(x,c,c+.7,.1)*.8*sin(.8,x-c);a-=.25*on(x,c,c+1.5,.2)}
  if(kind==='spasm'){let flat=1;for(let c=0;c<42;c+=6)flat*=1-.9*on(x,c+.9,c+2.6,.12);e=(e+.5*sin(.37,x)+.4*sin(.9,x+1.3)*Math.sin(1.7*x))*flat}
  if(kind==='breath'){a=1-on(x,8,19);e=al*(1-on(x,6,22))+(on(x,6,11)+on(x,17,22))*.6*sin(.6,x);rate=.8*(1-.85*on(x,1,16,.6));bp=1-.6*on(x,3,16,1);m+=.9*on(x,-9,0)*(.4+pls(.4,x,1))+1.6*on(x,11,13.5,.2)}
  if(kind==='jitter'){rate=.95;m+=1.7*on(x,0,21,.3)*pls(1.1,x,2)}
  if(kind==='nod_sleep'){e=.55*sin(.33,x)+.2*sin(.6,x+.7);a=.25;for(const c of [-3,9,13,31])m+=2.2*on(x,c,c+.4,.06)}
  const was=Math.floor(ph);ph+=rate*60/N;o.aware.push(+a.toFixed(3));o.eeg.push(+e.toFixed(3));o.bp.push(+bp.toFixed(3));o.ecg.push(Math.floor(ph)>was?1:0);o.emg.push(+(m*rnd()).toFixed(3))}
 return o}
if(typeof module!=='undefined')module.exports={eventRead,eventTracks,kidRead};
