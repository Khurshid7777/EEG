// What a closed artery of the brain takes away (increment 198). Pure functions: the tests run them in node.
// M: {p: x,y,z (mesh units, x>0 left), s: depth of the fold, c: centre number, t: artery number, area: cm2 per point}
const VC={movement:1,sensation:2,vision:3,hearing:4,broca:5,wernicke:6,prefrontal:7,spatial:8};
function vesPrepare(M,electrodes){const n=M.t.length,part=new Array(n).fill('');for(let i=0;i<n;i++){const x=Math.abs(M.p[3*i]),y=M.p[3*i+1];part[i]=x<.15?'foot':y>.72?'trunk':y>.645?'arm':y>.45?'hand':y>.13?'face':'mouth'}
 // the border zone: less than about 1.2 cm to another main artery, on the outer side
 const edge=new Uint8Array(n),main=i=>M.t[i]===3?2:M.t[i],out=[];for(let i=0;i<n;i++)if(M.s[i]<140)out.push(i);const cell=new Map(),key=(x,y,z)=>x+','+y+','+z,q=.16;for(const i of out){const k=key(...[0,1,2].map(j=>Math.floor(M.p[3*i+j]/q)));cell.has(k)?cell.get(k).push(i):cell.set(k,[i])}
 for(let i=0;i<n;i++){if(Math.abs(M.p[3*i])<.12)continue;const g=[0,1,2].map(j=>Math.floor(M.p[3*i+j]/q));look:for(let a=-1;a<2;a++)for(let b=-1;b<2;b++)for(let c=-1;c<2;c++)for(const h of cell.get(key(g[0]+a,g[1]+b,g[2]+c))||[])if(main(h)!==main(i)&&M.p[3*h]*M.p[3*i]>0&&(M.p[3*h]-M.p[3*i])**2+(M.p[3*h+1]-M.p[3*i+1])**2+(M.p[3*h+2]-M.p[3*i+2])**2<q*q){edge[i]=1;break look}}
 // which cortex lies under an electrode: within 3.5 cm, near points and the outer side weigh more
 const E=electrodes.map(e=>{const l=[];for(let i=0;i<n;i++){if(M.s[i]>=140)continue;const d=Math.hypot(...[0,1,2].map(k=>M.p[3*i+k]-e.at[k]))*7.85;if(d<3.5)l.push([i,M.area[i]*(1-d/3.5)])}return {name:e.name,l}});
 return {M,n,part,edge,E}}
function vesHit(D,X,k,side){const a=D.arteries[k],h=new Uint8Array(X.n),s=side==='L'?1:-1;for(let i=0;i<X.n;i++)if(X.M.p[3*i]*s>0&&(a.cortex.includes(X.M.t[i])||(a.cortex.includes('border')&&X.edge[i])))h[i]=1;return h}
function vesState(D,X,k,side){
 const a=D.arteries[k],hit=vesHit(D,X,k,side),twin=vesHit(D,X,k,'L'),s=side==='L'?1:-1,deep=x=>a.deep.includes(x),other=side==='L'?'R':'L';
 const share=(c,f)=>{let u=0,v=0;for(let i=0;i<X.n;i++)if(X.M.c[i]===c&&X.M.p[3*i]*s>0&&(!f||f(X.part[i]))){v+=X.M.area[i];u+=hit[i]*X.M.area[i]}return v?u/v:0};
 // the places of speech are marked on the left; the right side is judged by its mirror
 const mirror=c=>{let u=0,v=0;for(let i=0;i<X.n;i++)if(X.M.c[i]===c&&X.M.p[3*i]>0){v+=X.M.area[i];u+=twin[i]*X.M.area[i]}return v?u/v:0};
 const PART={face:p=>p==='face'||p==='mouth',arm:p=>p==='hand'||p==='arm',leg:p=>p==='foot'},border=a.cortex.includes('border');
 const lost=c=>border?[]:Object.keys(PART).filter(p=>share(c,PART[p])>=.5),both=l=>['face','arm','leg'].filter(x=>l.includes(x)),big=!border&&k!=='lac';
 const weak=border?['arm_top','leg_top']:deep('capsule')?['face','arm','leg']:lost(1),numb=border?[]:both(lost(2)),left=side==='L',say=big&&mirror(5)>=.5,hear=big&&mirror(6)>=.5,v=share(3);
 let area=0;for(let i=0;i<X.n;i++)area+=hit[i]*X.M.area[i];
 return {key:k,lesion:side,side:other,weak:both(weak).length?both(weak):weak,numb,speech:left?(say&&hear?'all':say?'say':hear?'understand':''):'',neglect:!left&&hear,gaze:big&&say&&hear,field:v>=.5||(big&&say&&hear)?'half':hear?'upper':'',
  eye:deep('eye')?side:'',both:deep('stem_both'),stem:deep('stem_side'),conscious:deep('stem_both'),area,eeg:border?[]:X.E.filter(e=>{let u=0,w=0;for(const [i,q] of e.l){w+=q;u+=q*hit[i]}return w&&u/w>=.5}).map(e=>e.name)}}
// the same as marks of the examination
function vesMarks(E,r){const m={'sudden|M':'bad'},h=r.side,set=(l,s,v)=>{for(const k of l)if(E.tests[k]||E.midline[k])m[k+'|'+s]=v||'bad'},T=Object.entries(E.tests);
 const limb=(p,s)=>T.filter(([,t])=>t.kind==='power'&&t.part===p).forEach(([k])=>{m[k+'|'+s]='bad'});
 if(r.weak.includes('face'))set(['smile'],h);if(r.weak.includes('arm')){limb('hand',h);set(['r_biceps','r_triceps'],h,'high')}if(r.weak.includes('leg')){limb('leg',h);set(['r_knee','r_ankle'],h,'high');set(['babinski'],h)}
 if(r.weak.includes('arm_top'))set(['sh_abd'],h);if(r.weak.includes('leg_top'))set(['hip_flex'],h);
 if(r.numb.includes('arm'))set(['s_index','s_little'],h);if(r.numb.includes('leg'))set(['s_foot_top'],h);if(r.speech)m['speech|M']='bad';if(r.neglect)set(['neglect'],h);if(r.field)set(['field'],h);
 if(r.both){for(const s of 'LR'){limb('hand',s);limb('leg',s);set(['babinski'],s)}m['diplopia|M']=m['breath|M']='bad'}
 if(r.stem){set(['ataxia_arm','ataxia_leg','horner'],r.lesion);set(['pain_arm','pain_leg'],h);m['breath|M']='bad'}
 return m}
if(typeof module!=='undefined')module.exports={vesPrepare,vesHit,vesState,vesMarks};
