// Curves drawn from the numbers of the table (increment 202). Not a recording: the shape and the distances are conventional.
// a motor response: onset ms, height, length ms
function enWave(t,on,amp,dur){const u=(t-on)/dur;if(u<=0||u>=1.6)return 0;return amp*(u<1?Math.sin(Math.PI*u)*(1.25-.5*u):-.35*Math.sin(Math.PI*(u-1)/.6))}
function enmgTraces(D,v,n,s){
 const g=m=>{const x=v[`${n}.${m}|${s}`];return x===undefined||x===''?null:+x},leg=n==='fibular'||n==='tibial',far=leg?320:220,rows=[],dur=g('dur')||5,durp=g('durp')||dur*1.08,near=leg?'у стопы':'у запястья',up=leg?(n==='fibular'?'ниже колена':'под коленом'):n==='ulnar'?'ниже локтя':'у локтя';
 const add=(id,name,on,amp,d,unit)=>rows.push({id,name,on,amp,dur:d,unit});
 if(g('amp')!==null&&(g('dml')!==null||g('amp')===0)){add('near','Раздражают '+near,g('dml')||0,g('amp'),dur,'мВ');
  if(g('ampp')!==null&&(g('cv')||g('ampp')===0)){const on=(g('dml')||0)+(g('cv')?far/g('cv'):0);add('far','Раздражают '+up,on,g('ampp'),durp,'мВ');if(g('ampe')!==null&&g('cve'))add('over','Раздражают '+(leg?'выше колена':'выше локтя'),on+100/g('cve'),g('ampe'),durp,'мВ')}}
 if(g('f')!==null)add('f','F-волна: до спинного мозга и обратно',g('f'),g('f')===0?0:.3,4,'мВ');
 if(g('samp')!==null&&(g('slat')||g('scv')||g('samp')===0))add('sens','Чувствительный ответ',g('slat')||(g('scv')?140/g('scv'):0),g('samp'),1.6,'мкВ');
 return rows}
// ten responses to stimulation three times a second: the fall is deepest at the fourth or fifth
function enmgTrain(drop){return Array.from({length:10},(_,i)=>1-drop/100*[0,.55,.85,1,1,.95,.9,.87,.85,.85][i])}
// drawn needle discharges at rest, microvolts, 4000 a second
function enmgRest(kind,n=6000){const x=new Float32Array(n),spike=(at,a,w)=>{for(let i=0;i<w*4;i++){const u=i/w;if(at+i<n)x[at+i]+=a*Math.sin(Math.PI*u)*Math.exp(-u*1.1)}};let r=7;const rnd=()=>(r=r*16807%2147483647)/2147483647;for(let i=0;i<n;i++)x[i]=(rnd()-.5)*8;
 if(kind==='fresh'){for(let i=150;i<n;i+=430)spike(i,130,5);for(let i=330;i<n;i+=610)spike(i,-90,9)}else if(kind==='fasc'){for(const [i,a] of [[900,900],[3300,650],[5200,1050]]){spike(i,a,16);spike(i+22,-a*.5,14)}}
 else{let i=300,k=0;while(i<n-40){const u=(i-300)/(n-300);spike(i,60+420*Math.sin(Math.PI*Math.min(1,u*1.15+.1))**2,6);i+=Math.round(38+70*Math.abs(u-.4)*2);k++}}return x}
if(typeof module!=='undefined')module.exports={enWave,enmgTraces,enmgTrain,enmgRest};
