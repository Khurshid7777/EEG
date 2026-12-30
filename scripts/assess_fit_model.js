// One number (the visible signal) is set so that half of the patches of 10 cm2 are seen; the rest is a prediction.
const fs=require('fs'),X0=require('./nerve_fit.js'),m=JSON.parse(fs.readFileSync(process.argv[2])),buf=(b,T)=>{const u=Buffer.from(b,'base64');return new T(u.buffer.slice(u.byteOffset,u.byteOffset+u.length))};
const M={p:Float32Array.from(buf(m.p,Int16Array),x=>x/2e4),f:buf(m.f,Uint16Array),s:buf(m.s,Uint8Array),c:buf(m.c,Uint8Array)},X=X0.fitPrepare(M,m.electrodes);
let seed=184;const rnd=()=>(seed=(seed*1103515245+12345)%2147483648)/2147483648,rows=[];
const out=X.s.reduce((a,s,i)=>a+(s<115?X.area[i]:0),0),all=X.area.reduce((a,b)=>a+b,0);
while(rows.length<400){const i=Math.floor(rnd()*X.n),x=Math.abs(X.p[3*i]),y=X.p[3*i+1];if(X.s[i]>90||x<.3||(y<-.35))continue;           // on the outer side, crown of a gyrus
 const g=X0.fitGrow(X,X0.fitDistance(X,[i],9),9);rows.push([2,4,5.9,8,10,12,15,20,30].map(a=>{const k=g.O.findIndex(o=>o>=a);return k<0?null:Math.max(...g.V.map(v=>Math.abs(v[k])))}))}
const at10=rows.map(r=>r[4]).sort((a,b)=>a-b),T=at10[200];console.log(JSON.stringify({outer_area:Math.round(out),area:Math.round(all),threshold:T,seen:Object.fromEntries([2,4,5.9,8,10,12,15,20,30].map((a,j)=>[a,+(rows.filter(r=>r[j]!==null&&r[j]>=T).length/rows.filter(r=>r[j]!==null).length).toFixed(2)]))}));
const spot=(h,c,ok)=>{const l=[];for(let i=0;i<X.n;i++)if(X.c[i]===c&&X.p[3*i]*h>0&&ok(i))l.push(i);const q=[0,1,2].map(k=>l.reduce((a,i)=>a+X.p[3*i+k],0)/l.length);return X0.nearest(X,q,i=>l.includes(i)&&X.s[i]<150)};
for(const [n,c,part] of [['кисть',1,'hand'],['стопа',1,'foot'],['лицо',1,'face'],['зрение',3,null],['висок',4,null]])for(const h of [1,-1]){const i=spot(h,c,i=>!part||X0.fitPart(X,i)===part),g=X0.fitGrow(X,X0.fitDistance(X,[i],9),9);let k=0;while(k<91&&Math.max(...g.V.map(v=>Math.abs(v[k])))<T)k++;const e=m.electrodes.map((e,j)=>[e.name,g.V[j][Math.min(k,90)]/T]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,4).map(x=>x[0]+' '+x[1].toFixed(1));
 console.log(n,h>0?'слева':'справа',k<91?`виден при радиусе ${(k/10).toFixed(1)} см, ${Math.round(k/.83)} с, площадь ${g.O[k].toFixed(0)}`:'не виден до 9 см',e.join(', '))}
