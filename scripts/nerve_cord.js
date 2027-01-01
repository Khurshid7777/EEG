// What is lost when a part of the spinal cord is damaged (increment 195). Pure functions: the tests run them in node.
// Parts, each with a side: fg, fc: vibration and position of the legs and of the arms; arm, leg: the way to the muscles; pa, pl: pain
// and cold, arms with upper trunk and the rest; ah, dh: front and back horn; sym: sympathetic. comm: where pain crosses, no side.
const CORD=['C2','C3','C4','C5','C6','C7','C8','T1','T2','T3','T4','T5','T6','T7','T8','T9','T10','T11','T12','L1','L2','L3','L4','L5','S1','S2','S3'],CI=r=>CORD.indexOf(r);
function cordParts(level){const p=['fg','leg','pl','ah','dh'];if(level<=CI('T6'))p.push('fc','pa');if(level<=CI('T1'))p.push('arm');if(level<=CI('L2')||level>=CI('S2'))p.push('sym');return new Set(p.flatMap(k=>[k+'|L',k+'|R']).concat('comm'))}
const cordPreset=(D,k,side)=>{const p=D.presets[k];return p.parts.flatMap(x=>x==='comm'?['comm']:p.one?[x+'|'+side]:[x+'|L',x+'|R'])};
function cordState(E,{level,n,parts,early}){
 const a=level,b=Math.min(CORD.length-1,level+n-1),on=new Set();                  // a part counts at every damaged segment where it exists
 for(let i=a;i<=b;i++){const have=cordParts(i);for(const p of parts)if(have.has(p))on.add(p)}
 const has=(p,h)=>on.has(p+'|'+h),far=h=>h==='L'?'R':'L',seg=i=>i>=a&&i<=b,zero=()=>({L:new Uint8Array(CORD.length),R:new Uint8Array(CORD.length)}),pain=zero(),vib=zero(),power={},reflex={},signs=new Set();
 CORD.forEach((r,i)=>{for(const h of 'LR'){const top=i<=CI('T6');
  if((has('dh',h)&&seg(i))||(on.has('comm')&&i>=a&&i<=b+1)||(has(top?'pa':'pl',far(h))&&i>=a+2))pain[h][i]=1;                    // crosses one or two segments above its entry
  if(i>=a&&has(top?'fc':'fg',h))vib[h][i]=1}});
 for(const [k,t] of Object.entries(E.tests)){if(!t.roots.length||!['power','reflex'].includes(t.kind))continue;const rs=t.roots.map(CI),arm=rs[0]<=CI('T1');
  for(const h of 'LR'){const low=(has('ah',h)||(t.kind==='reflex'&&has('dh',h)))&&rs.some(seg),high=has(arm?'arm':'leg',h)&&rs[0]>=a&&!low;if(low)(t.kind==='power'?power:reflex)[k+'|'+h]='low';else if(high)t.kind==='power'?power[k+'|'+h]=early?'early':'high':reflex[k+'|'+h]=early?'low':'high'}}
 for(const h of 'LR'){if(has('leg',h)&&a<=CI('S1')&&!early)signs.add('babinski|'+h);if(has('sym',h)&&a<=CI('T2'))signs.add('horner|'+h)}
 const two=p=>has(p,'L')&&has(p,'R');
 if(two('leg')&&two('pl')||two('ah')&&b>=CI('S2')||two('leg')&&two('ah')&&two('sym'))signs.add('bladder');
 if(b>=CI('S2')&&pain.L[CI('S3')]&&pain.R[CI('S3')]&&a>=CI('L1'))signs.add('saddle');
 if(two('leg')&&a<=CI('C5')&&two('arm')||two('ah')&&a<=CI('C5')&&b>=CI('C3'))signs.add('breath');
 if(two('fg')&&a<=CI('L5'))signs.add('closed');
 // a border on the trunk or at the limbs with everything below it lost on both sides
 if(['L','R'].every(h=>pain[h][CI('L1')]&&pain[h][CI('S1')])&&a>CI('C4')&&a<=CI('L1'))signs.add('level');
 return {pain,vib,power,reflex,signs:[...signs],a,b,early:!!early}}
// a slow illness of the list is not urgent by itself; a damage put together by hand is judged by its signs
function cordHurry(D,k,s){const p=D.presets[k],g=s.signs;const legs=Object.keys(s.power).some(x=>/^(foot|toe|knee|hip)/.test(x));if(p?!p.urgent:!legs&&!['bladder','level','saddle','breath'].some(x=>g.includes(x)))return '';return 'Это срочно: нужны скорая и МРТ всего позвоночника сразу, а не через неделю.'+(g.includes('breath')?' На этом уровне может отказать дыхание.':'')}
// the same as marks of the examination
function cordMarks(E,s){const m={};for(const [k,t] of Object.entries(E.tests)){if(t.kind!=='sense'||!t.roots.length)continue;for(const h of 'LR')if(t.roots.every(r=>s.pain[h][CI(r)]&&s.vib[h][CI(r)]))m[k+'|'+h]='bad'}
 for(const k in s.power)m[k]='bad';for(const k in s.reflex)m[k]=s.reflex[k];
 for(const h of 'LR'){if(s.vib[h][CI('L5')])m['vibration|'+h]='bad';const one=(k,l)=>{if(l.every(r=>s.pain[h][CI(r)]))m[k+'|'+h]='bad'};one('pain_arm',['C6','C7']);one('pain_leg',['L4','S1'])}
 for(const x of s.signs)if(/babinski|horner/.test(x))m[x]='bad';else if(x==='bladder'||x==='saddle')m['saddle|M']='bad';else if(['breath','closed','level'].includes(x))m[x+'|M']='bad';return m}
if(typeof module!=='undefined')module.exports={CORD,cordParts,cordPreset,cordState,cordMarks,cordHurry};
