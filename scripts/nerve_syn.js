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
 const K=d.kind;if(['myot','lems','icu','block'].includes(K)){const hz=K==='myot'?4000:10000,rows=[],add=(name,len,f,hot)=>{const y=[];for(let i=0;i<len*hz;i++)y.push(Math.round(f(i/hz)*1000)/1000);rows.push({name,y,hot:!!hot})};
  // the answer of a muscle: onset ms, height mV, length ms
  const M=(on,a,w)=>t=>{const u=(t*1000-on)/w;return u<=0||u>=1.35?0:a*(u<1?Math.sin(Math.PI*u)*(1.2-.4*u):-.3*Math.sin(Math.PI*(u-1)/.35))};
  if(K==='myot'){add('Игла в мышце, покой',2.4,t=>{const e=.25+.75*Math.pow(Math.sin(Math.PI*(t/2.4*2+.12)),2),ph=57*t-46/(4*Math.PI*2/2.4)*(Math.sin(4*Math.PI*(t/2.4)+.24*Math.PI)),q=ph-Math.floor(ph);return e*(syg(q,.3,.05)*1.0-.8*syg(q,.42,.06))},true);return {hz,rows,unit:'с',span:2.4,kind:K}}
  if(K==='lems'){add('До усилия',.03,M(4,1.1,6));add('Сразу после усилия 10 секунд',.03,M(4,3.4,6),true)}
  if(K==='icu'){add('Здоровая мышца',.03,M(4,8,6));add('После реанимации: мышца',.03,M(4.5,1.8,13),true)}
  if(K==='block'){add('Ток у запястья',.03,M(3.5,8,6));add('Ток у локтя',.03,M(7.6,7.4,6.2));add('Ток выше, на плече',.03,M(10.4,2.3,6.4),true)}
  return {hz,rows,unit:'мс',span:30,kind:K}}
 const hz=200,T=8,rows=[];
 SYC.forEach(([name,s,z],c)=>{const own=d.side==='L'?s<0:d.side==='R'?s>0:true,y=[];let hot=false,g=0;
  if(K==='sw'||K==='poly'){g=[1,.55,.8,.6][z];hot=true}else if(K==='tri'){g=[1,.55,.75,.38][z];hot=true}else if(K==='psw'){g=[.95,.7,1,.8][z];hot=true}else if(K==='ncse'){g=[.9,.8,1,.7][z];hot=true}
  else if(K==='lpd'){g=own?[.55,1,.4,.12][z]:.05;hot=own&&z<2}else if(K==='ct'){g=own?[.2,.75,1,.12][z]:.06;hot=own&&(z===1||z===2)}else if(K==='temporal'){g=own?[.45,1,.4,.15][z]:.08;hot=own&&z===1}
  for(let i=0;i<T*hz;i++){const t=i/hz;let v=synoise(t,c)*(K==='psw'?.45:K==='tri'||K==='lpd'||K==='ncse'?.8:.7);
   if(z===3&&['sw','poly','ct','temporal'].includes(K))v+=13*Math.sin(2*Math.PI*9.7*t+c)*(.6+.4*Math.sin(2*Math.PI*.4*t));
   if(K==='tri'||K==='lpd'&&own)v+=9*Math.sin(2*Math.PI*.55*t+c*.3)*(K==='lpd'?g:1);if(K==='psw')v+=17*Math.sin(2*Math.PI*.62*t+c*.4)+10*Math.sin(2*Math.PI*2.3*t+c);
   if(K==='sw'||K==='poly'){const on=d.from,off=d.to;if(t>=on&&t<off){const u=(t-on)*d.hz,p=u-Math.floor(u);v=v*.35+g*1.05*sywave[K](p,1/d.hz)}}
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
