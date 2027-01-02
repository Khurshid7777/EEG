// Drawings for the illnesses (increment 228). Made by formulas: the rhythm, the side and the proportions follow the text; not recordings.
const SYC=[['Лоб слева',-1,0],['Лоб справа',1,0],['Висок слева',-1,1],['Висок справа',1,1],['Центр слева',-1,2],['Центр справа',1,2],['Затылок слева',-1,3],['Затылок справа',1,3]];
const syg=(t,m,w)=>Math.exp(-(t-m)*(t-m)/(2*w*w)),synoise=(t,c)=>{let y=0;for(let i=1;i<=9;i++)y+=Math.sin(2*Math.PI*t*(1.3*i+.37*((c*7+i*3)%5))+c*2.1*i+i*i)/Math.sqrt(i);return y*3.2};
// one wave: p is the phase 0..1 of a period T (s)
const sywave={sw:(p,T)=>-100*syg(p*T,.045,.013)-68*Math.sin(Math.PI*Math.max(0,Math.min(1,(p*T-.09)/(T-.11)))),
 poly:(p,T)=>-70*syg(p*T,.03,.010)-85*syg(p*T,.065,.010)-65*syg(p*T,.10,.010)-62*Math.sin(Math.PI*Math.max(0,Math.min(1,(p*T-.13)/(T-.14)))),
 tri:(p,T)=>-28*syg(p*T,.10,.030)+78*syg(p*T,.24,.050)-34*syg(p*T,.42,.060),
 psw:(p,T)=>-85*syg(p*T,.20,.028)+38*syg(p*T,.30,.045),
 lpd:(p,T)=>-90*syg(p*T,.20,.022)+30*syg(p*T,.28,.030)-34*syg(p*T,.48,.090)};
function synTraces(d){
 const K=d.kind;if(['myot','lems','icu','block','syr','sma','mep','b12','vep','myo','et','pd'].includes(K)){const hz={myot:4000,et:1000,pd:1000,b12:2000,vep:2000}[K]||10000,rows=[],add=(name,len,f,hot)=>{const y=[];for(let i=0;i<len*hz;i++)y.push(Math.round(f(i/hz)*1000)/1000);rows.push({name,y,hot:!!hot})};
  // the answer of a muscle: onset ms, height mV, length ms
  const M=(on,a,w)=>t=>{const u=(t*1000-on)/w;return u<=0||u>=1.35?0:a*(u<1?Math.sin(Math.PI*u)*(1.2-.4*u):-.3*Math.sin(Math.PI*(u-1)/.35))};
  if(K==='myot'){add('Игла в мышце, покой',2.4,t=>{const e=.25+.75*Math.pow(Math.sin(Math.PI*(t/2.4*2+.12)),2),ph=57*t-46/(4*Math.PI*2/2.4)*(Math.sin(4*Math.PI*(t/2.4)+.24*Math.PI)),q=ph-Math.floor(ph);return e*(syg(q,.3,.05)*1.0-.8*syg(q,.42,.06))},true);return {hz,rows,unit:'с',span:2.4,kind:K}}
  if(K==='lems'){add('До усилия',.03,M(4,1.1,6));add('Сразу после усилия 10 секунд',.03,M(4,3.4,6),true)}
  if(K==='icu'){add('Здоровая мышца',.03,M(4,8,6));add('После реанимации: мышца',.03,M(4.5,1.8,13),true)}
  if(K==='block'){add('Ток у запястья',.03,M(3.5,8,6));add('Ток у локтя',.03,M(7.6,7.4,6.2));add('Ток выше, на плече',.03,M(10.4,2.3,6.4),true)}
  if(K==='syr'){add('Мышца кисти, здоровая',.03,M(4,9,6));add('Мышца кисти, больная',.03,M(4.2,2.4,6),true);add('Чувствительный ответ мизинца: цел',.03,M(2.5,6,2.2))}
  // one motor unit: a few phases; the survivors of a loss of cells are tall and long
  const U=(on,a,w)=>t=>{const q=(t*1000-on)/w;return a*(-.35*syg(q,-.55,.22)+syg(q,0,.16)-.55*syg(q,.45,.25))};
  if(K==='sma'){add('Здоровая мышца',.03,t=>U(5,1,4)(t)+U(13,.7,4)(t)+U(21,.9,4)(t));add('Оставшаяся двигательная клетка',.03,t=>U(13,4.6,9)(t),true)}
  if(K==='mep'){add('Нога, здоровый человек',.06,t=>{const q=t*1000;return 2.2*(syg(q,31,1.8)-.8*syg(q,35.5,2)+.4*syg(q,40,2.2))});add('Инфаркт спинного мозга: ответа нет',.06,t=>.03*Math.sin(t*900),true);return {hz,rows,unit:'мс',span:60,kind:K}}
  // evoked potentials: peaks in ms
  if(K==='b12'){const P=(m,a)=>t=>{const q=t*1000;return .04*Math.sin(q*.5)+a*(-.45*syg(q,m-8,3)+syg(q,m,3.4)-.6*syg(q,m+10,4.5))};add('Ответ с ноги, здоровый',.08,P(38,2));add('Нехватка B12: поздний и слабый',.08,P(49,.9),true);return {hz,rows,unit:'мс',span:80,kind:K}}
  if(K==='vep'){const P=(m,a)=>t=>{const q=t*1000;return .15*Math.sin(q*.09)+a*(-.45*syg(q,m-27,9)+syg(q,m,12)-.55*syg(q,m+38,15))};add('Здоровый глаз',.25,P(100,8));add('Больной глаз: поздний',.25,P(125,6.5),true);return {hz,rows,unit:'мс',span:250,kind:K}}
  if(K==='myo'){const at=50;add('ЭЭГ над другой стороной, сложено 100 вздрагиваний',.1,t=>{const q=t*1000;return .05*Math.sin(q*.35)+.7*syg(q,at-d.lag,3.2)-1*syg(q,at-d.lag+10,4.5)},true);add('ЭМГ мышцы кисти',.1,t=>{const q=t*1000-at;return q<0||q>32?.02*Math.sin(t*9e3):Math.sin(Math.PI*q/32)*Math.sin(q*2.1+.6)*(.75+.25*Math.sin(q*5.3))*.95},true);return {hz,rows,unit:'мс',span:100,kind:K}}
  if(K==='et'||K==='pd'){const f=d.hz,B=(amp)=>t=>{const u=t*f,p=u-Math.floor(u),e=syg(p,.5,.13)*amp(t)+.04;return e*Math.sin(2*Math.PI*173*t+3*Math.sin(41*t))*(.8+.2*Math.sin(2*Math.PI*61*t))},low=()=>.06,on=()=>1;
   add('Рука лежит',4,B(K==='et'?low:on),K==='pd');add('Рука вытянута',4,B(K==='et'?on:t=>t<1.7?.06:Math.min(1,.06+(t-1.7)/.7)),true);return {hz,rows,unit:'с',span:4,kind:K}}
  return {hz,rows,unit:'мс',span:30,kind:K}}
 const hz=200,T=8,rows=[];
 SYC.forEach(([name,s,z],c)=>{const own=d.side==='L'?s<0:d.side==='R'?s>0:true,y=[];let hot=false,g=0;
  if(K==='hyps'||K==='edb'){g=K==='edb'?[1,.8,.85,.5][z]:1;hot=true}else if(K==='pnes'){g=0}else if(K==='sw'||K==='ssw'||K==='poly'){g=[1,.55,.8,.6][z];hot=true}else if(K==='tri'){g=[1,.55,.75,.38][z];hot=true}else if(K==='psw'){g=[.95,.7,1,.8][z];hot=true}else if(K==='ncse'){g=[.9,.8,1,.7][z];hot=true}
  else if(K==='lpd'){g=own?[.55,1,.4,.12][z]:.05;hot=own&&z<2}else if(K==='ct'){g=own?[.2,.75,1,.12][z]:.06;hot=own&&(z===1||z===2)}else if(K==='temporal'){g=own?[.45,1,.4,.15][z]:.08;hot=own&&z===1}
  for(let i=0;i<T*hz;i++){const t=i/hz;let v=synoise(t,c)*(K==='psw'?.45:K==='tri'||K==='lpd'||K==='ncse'?.8:.7);
   if(K==='hyps'){v=0;for(let q=1;q<=4;q++)v+=62*Math.sin(2*Math.PI*t*(.55*q+.13*((c*3+q*5)%7))+c*1.9*q+q)/Math.sqrt(q);for(let q=0;q<11;q++){const at=((c*2.63+q*1.17+Math.sin(c*5+q*3)*.4)%8+8)%8;v+=-(95+30*Math.sin(c*3+q))*syg(t,at,.028)}}
   else if(K==='edb'){const s=Math.sin(2*Math.PI*d.hz*t);v=v*.5-46*g*s+g*13*Math.max(0,s)*Math.sin(2*Math.PI*24*t+c)}
   else if(K==='pnes'){const m=t>2.2?[1,.9,.45,.12][z]:0;v+=m*(15*Math.sin(2*Math.PI*37*t+c*2)*(.6+.4*Math.sin(2*Math.PI*1.3*t))+16*Math.sin(2*Math.PI*(.9+.1*Math.sin(t))*t+c));if(z===3)v+=17*Math.sin(2*Math.PI*9.7*t+c)}
   if(z===3&&['sw','poly','ct','temporal'].includes(K))v+=13*Math.sin(2*Math.PI*9.7*t+c)*(.6+.4*Math.sin(2*Math.PI*.4*t));
   if(K==='tri'||K==='lpd'&&own)v+=9*Math.sin(2*Math.PI*.55*t+c*.3)*(K==='lpd'?g:1);if(K==='psw')v+=17*Math.sin(2*Math.PI*.62*t+c*.4)+10*Math.sin(2*Math.PI*2.3*t+c);
   if(K==='ssw')v+=16*Math.sin(2*Math.PI*(1.1+.13*(c%3))*t+c*1.3)+10*Math.sin(2*Math.PI*2.9*t+c*2);if(K==='sw'||K==='ssw'||K==='poly'){const on=d.from,off=d.to;if(t>=on&&t<off){const u=(t-on)*d.hz,p=u-Math.floor(u);v=v*.35+g*1.05*sywave[K==='ssw'?'sw':K](p,1/d.hz)}}
   else if(K==='tri'||K==='psw'||K==='lpd'){const L=1/d.hz,lag=K==='tri'?z*.02:0,u=(t-lag)*d.hz+4,p=u-Math.floor(u);v+=g*1.15*sywave[K](p*(K==='tri'?L/Math.min(L,.571):1),K==='tri'?Math.min(L,.571):L)}
   else if(K==='ncse'){const on=z===1&&s<0?0:s<0?1.5:3.5,a=Math.max(0,Math.min(1,(t-on)/1.2+(on?0:.6))),ph=3*t-t*t/12,p=ph-Math.floor(ph);v+=(z===1?1:g)*a*(-85*syg(p,.14,.045)-45*syg(p,.55,.17)+22)}
   else if(K==='ct'){for(const m of [.9,1.5,2.9,3.5,4.0,5.6,6.1,7.2])v+=g*1.3*(-95*syg(t,m,.030)+45*syg(t,m+.10,.050)-18*syg(t,m-.07,.025))}
   else if(K==='temporal'){const a=t<2?0:Math.min(1,(t-2)/3.5);v+=g*75*a*(Math.sin(2*Math.PI*d.hz*t)+.28*Math.sin(4*Math.PI*d.hz*t+.8))}
   y.push(Math.round(v*10)/10)}
  rows.push({name,y,hot})});
 return {hz,rows,unit:'с',span:T,kind:K}}
// the stations of the common line for a place of the examination; [] when the place is not on the way of an arm or a leg
function synLine(id){if(['facial','trigeminal','oculomotor','cerebellum'].includes(id))return [];if(/^[CTLS]\d/.test(id)||id==='cauda')return ['root'];if(/^plexus/.test(id))return ['plexus'];if(id==='acute')return ['nerve','plexus','root'];if(id==='junction')return ['junction'];if(id==='muscle')return ['muscle'];
 if(/^cord|^neuron|^combined/.test(id))return ['cord'];if(/^stem_both|^brainstem/.test(id))return ['stem'];if(/^brain_|^capsule|^thalamus|^hemisphere/.test(id))return ['brain'];return ['nerve']}
if(typeof module!=='undefined')module.exports={synTraces,synLine};
