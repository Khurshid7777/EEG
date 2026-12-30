// What a drawn area of numbness looks like (increment 183). Pure functions: the tests run them in node.
// S: {nerve, root: numbers per point; names, roots}, pos: x,y,z per point (x>0 is the patient's left)
function skinPlaces(S,pos){
 const n=S.nerve.length,out=[],SD={L:'слева',R:'справа'},X=i=>pos[3*i],Y=i=>pos[3*i+1],face=i=>/Тройничный/.test(S.names[S.nerve[i]][1]),arm=i=>Math.abs(X(i))>.2&&Y(i)<1.36;
 const add=(id,name,kind,test,note)=>{const m=new Uint8Array(n);let c=0;for(let i=0;i<n;i++)if(test(i)){m[i]=1;c++}if(c)out.push({id,name,kind,mask:m,count:c,note:note||''})};
 const byName={};S.names.forEach((x,i)=>{if(i)byName[x[1]]=i});const N=(...l)=>new Set(l.map(x=>byName[x])),R=(...l)=>new Set(l.map(x=>S.roots.indexOf(x)));
 for(const s of 'LR'){const on=i=>s==='L'?X(i)>=0:X(i)<0,w=' '+SD[s];
  S.names.forEach((x,k)=>{if(k&&x[1]!=='Половой')add('n'+k+'|'+s,(/нерв/i.test(x[1])?x[1]:/^Трой/.test(x[1])?x[1].replace('Тройничный','Тройничный нерв'):x[1]+' нерв')+w,'nerve',i=>on(i)&&S.nerve[i]===k)});
  S.roots.forEach((x,k)=>{if(k&&!/^S[23]/.test(x))add('r'+x+'|'+s,'Корешок '+x+w,'root',i=>on(i)&&S.root[i]===k)});
  const sc=N('Малоберцовый','Икроножный','Большеберцовый'),fe=N('Бедренный','Подкожный нерв голени'),pl=R('C8','T1');
  add('sciatic|'+s,'Седалищный нерв'+w,'nerve',i=>on(i)&&sc.has(S.nerve[i]));add('femoral|'+s,'Бедренный нерв целиком'+w,'nerve',i=>on(i)&&fe.has(S.nerve[i]));
  add('trigeminal|'+s,'Тройничный нерв целиком'+w,'nerve',i=>on(i)&&face(i));add('plexus_low|'+s,'Нижняя часть плечевого сплетения'+w,'plexus',i=>on(i)&&pl.has(S.root[i]));
  const o=s==='L'?' справа':' слева';
  add('hand|'+s,'Вся кисть'+w+': мозг'+o+' или общее поражение нервов','brain',i=>on(i)&&arm(i)&&Y(i)<.91,'Граница по запястью не похожа на один нерв. Проверьте лицо, речь и вторую руку.');
  add('arm|'+s,'Вся рука'+w+': мозг'+o+' или сплетение','brain',i=>on(i)&&arm(i));add('leg|'+s,'Вся нога'+w+': мозг'+o+' или сплетение','brain',i=>on(i)&&!arm(i)&&Y(i)<.86);
  add('half|'+s,'Половина тела'+w+': мозг'+o+', чаще таламус','brain',i=>on(i),'Если началось внезапно, это возможный инсульт: вызывайте скорую.')}
 for(const [k,h] of [['стопы',.13],['стопы и голени до середины',.30],['ноги до колен',.47]])add('stocking'+h,'«Носки»: обе '+k+' — многие нервы сразу','poly',i=>!arm(i)&&Y(i)<h,'Обычно длинные нервы страдают первыми, поэтому начинается с пальцев ног.');
 add('gloves','«Носки и перчатки» — многие нервы сразу','poly',i=>arm(i)?Y(i)<.93:Y(i)<.47);
 add('saddle','Промежность («седло»): корешки конского хвоста','cauda',i=>S.nerve[i]===byName['Половой'],'Это срочно: спросите о мочеиспускании.');
 for(const [r,h] of [['T4',1.29],['T6',1.225],['T8',1.165],['T10',1.10],['T12',1.03],['L1',.97]])add('level'+r,`Всё ниже уровня ${r} с двух сторон: спинной мозг`,'cord',i=>!arm(i)&&Y(i)<h,'Граница на туловище: нужен срочный осмотр.');
 return out}
// the points stand closer on the hands, the feet and the face: every point counts with the area around it
function skinWeights(pos,F){const w=new Float32Array(pos.length/3);for(let i=0;i<F.length;i+=3){const [a,b,c]=[3*F[i],3*F[i+1],3*F[i+2]],u=[0,1,2].map(k=>pos[b+k]-pos[a+k]),v=[0,1,2].map(k=>pos[c+k]-pos[a+k]),s=Math.hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])/6*1e4;for(let k=0;k<3;k++)w[F[i+k]]+=s}return w}
// "inside": how much of the drawing lies in the area; "covered": how much of the area is drawn. The drawing lying inside weighs
// more, because only a part of the area is often numb.
function rankSkin(places,paint,w){let p=0;for(let i=0;i<paint.length;i++)p+=paint[i]*w[i];if(p<3)return [];      // square centimetres
 return places.map(h=>{let c=0,all=0;for(let i=0;i<paint.length;i++)if(h.mask[i]){all+=w[i];c+=paint[i]*w[i]}const inside=c/p,covered=c/all;return {id:h.id,name:h.name,kind:h.kind,note:h.note,inside,covered,score:c?1.25*inside*covered/(.25*inside+covered):0}}).filter(h=>h.score>.3).sort((a,b)=>b.score-a.score)}
if(typeof module!=='undefined')module.exports={skinPlaces,rankSkin,skinWeights};
