// A focal seizure spreading over the cortex and what 19 scalp electrodes get from it (increment 184). A teaching model:
// every piece of cortex is a dipole across the surface, the head is one even conductor, the wave spreads evenly.
// M: {p: x,y,z per point (mesh units, x>0 left), f: faces, s: sulcal depth 0..255, c: centre number}; U: cm per mesh unit
const FIT={U:7.85,SPEED:.083,THR:.217};           // cm/s: 0.83 mm/s, Schevon 2012 as cited by Liou 2020
// THR: half of the patches of 10 cm2 are visible (scripts/assess_fit_model.js)
function fitPrepare(M,electrodes){
 const n=M.s.length,p=M.p,U=FIT.U,area=new Float32Array(n),nor=new Float32Array(3*n),nb=Array.from({length:n},()=>[]);
 for(let i=0;i<M.f.length;i+=3){const t=[M.f[i],M.f[i+1],M.f[i+2]],[a,b,c]=t.map(x=>3*x),u=[0,1,2].map(k=>(p[b+k]-p[a+k])*U),v=[0,1,2].map(k=>(p[c+k]-p[a+k])*U),m=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]],s=Math.hypot(...m)/6;
  for(const x of t){area[x]+=s;for(let k=0;k<3;k++)nor[3*x+k]+=m[k]/6}
  for(const [x,y] of [[0,1],[1,2],[2,0]]){const g=t[x],h=t[y],d=Math.hypot(p[3*g]-p[3*h],p[3*g+1]-p[3*h+1],p[3*g+2]-p[3*h+2])*U;nb[g].push([h,d]);nb[h].push([g,d])}}
 // nor is the normal times the area. The electrode lies 1.3 cm of skull and skin above the cortex.
 const L=electrodes.map(e=>{const r=Math.hypot(...e.at),q=e.at.map(x=>x*U*(1+1.3/(r*U)-0)),w=new Float32Array(n);for(let i=0;i<n;i++){const d=[0,1,2].map(k=>q[k]-p[3*i+k]*U),l=Math.hypot(...d);w[i]=(nor[3*i]*d[0]+nor[3*i+1]*d[1]+nor[3*i+2]*d[2])/(l*l*l)}return w});
 for(let i=0;i<n;i++){let m=0;for(const w of L)m+=w[i]/L.length;for(const w of L)w[i]-=m}          // average reference
 return {n,p,s:M.s,c:M.c,area,nb,L}}
// distance along the cortex from the seed, cm
function fitDistance(X,seeds,lim=99){const d=new Float32Array(X.n).fill(1e9),B=[];const push=(i,v)=>{const k=Math.floor(v/.05);(B[k]=B[k]||[]).push(i)};for(const s of seeds){d[s]=0;push(s,0)}
 for(let k=0;k<B.length;k++){const q=B[k];if(!q)continue;for(let j=0;j<q.length;j++){const i=q[j];if(Math.floor(d[i]/.05)<k)continue;for(const [h,l] of X.nb[i]){const v=d[i]+l;if(v<d[h]&&v<lim){d[h]=v;push(h,v)}}}}return d}
// for a growing patch: signal of every electrode and area on the outside of the brain, by steps of 0.1 cm
function fitGrow(X,d,max=12){const S=Math.ceil(max/.1)+1,V=X.L.map(()=>new Float32Array(S)),O=new Float32Array(S);for(let i=0;i<X.n;i++){const k=Math.ceil(d[i]/.1);if(k<S){X.L.forEach((w,e)=>{V[e][k]+=w[i]});if(X.s[i]<115)O[k]+=X.area[i]}}for(let k=1;k<S;k++){for(const v of V)v[k]+=v[k-1];O[k]+=O[k-1]}return {V,O}}
// A large seizure does not beat in one time, so its far parts do not cancel each other: once seen, a signal stays at its greatest.
const fitHold=g=>{for(const v of g.V)for(let k=1;k<v.length;k++)if(Math.abs(v[k])<Math.abs(v[k-1]))v[k]=v[k-1];return g};
const nearest=(X,q,ok)=>{let b=1e9,j=0;for(let i=0;i<X.n;i++){if(ok&&!ok(i))continue;const d=(X.p[3*i]-q[0])**2+(X.p[3*i+1]-q[1])**2+(X.p[3*i+2]-q[2])**2;if(d<b){b=d;j=i}}return j};
// which part of the body a point of the motor or sensory strip works for
const fitPart=(X,i)=>{const x=Math.abs(X.p[3*i]),y=X.p[3*i+1];return x<.15?'foot':y>.72?'trunk':y>.645?'arm':y>.45?'hand':y>.13?'face':'mouth'};
if(typeof module!=='undefined')module.exports={fitHold,FIT,fitPrepare,fitDistance,fitGrow,nearest,fitPart};
