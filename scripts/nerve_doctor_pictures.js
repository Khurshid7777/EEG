// Pictures for the second doctor's sheet, taken from the page itself: node scripts/nerve_doctor_pictures.js PAGE.html OUT_DIR [body|vessels]
// The two parts can run side by side; without the last word both are taken.
const {chromium}=require('playwright'),path=require('path');(async()=>{const [page,out,only]=process.argv.slice(2),b=await chromium.launch({args:['--use-gl=swiftshader','--enable-webgl','--ignore-gpu-blocklist']});
const g=await b.newPage({viewport:{width:1200,height:1100},deviceScaleFactor:2,reducedMotion:'reduce'}),errs=[];g.on('pageerror',e=>errs.push(String(e)));await g.goto('file://'+path.resolve(page));await g.waitForTimeout(1000);const st='#stage{background:#fff!important;border-radius:0!important}#live,#clock{display:none!important}.lab{position:absolute;left:0;top:0;font:600 11px system-ui;color:#111;background:#ffffffd9;border-radius:3px;padding:0 2px}';
const shot=async(n,clip)=>{await g.waitForTimeout(500);await g.locator('#stage').scrollIntoViewIfNeeded();const q=await g.locator('#stage').boundingBox(),[x,y,w,h]=clip||[0,0,1,1];await g.screenshot({path:`${out}/${n}.png`,clip:{x:q.x+x*q.width,y:q.y+y*q.height,width:w*q.width,height:h*q.height}})};
if(only!=='vessels'){await g.click('#tabs [data-k=cord]');
const cut=async n=>{await g.locator('#cord_svg').screenshot({path:`${out}/${n}.png`})};
for(const [n,l] of [['blank_neck','C5'],['blank_chest','T8'],['blank_end','S2']]){await g.evaluate(l=>{cparts=new Set();cpre='';cl=CI(l);cn=1;cordPanel();document.querySelectorAll('#cord_svg [data-part]').forEach(e=>{const k=e.dataset.part.split('|')[0];e.setAttribute('fill',['ah','dh','sym','comm'].includes(k)?'#c9c4cc':'#f4f1ea');e.setAttribute('stroke','#8d8794')})},l);await cut(n)}
for(const k of await g.evaluate(()=>Object.keys(D.cord.presets))){await g.selectOption('#cord_pre',k);await cut('cord_'+k)}
// ---- the figure
await g.click('#tabs [data-k=skin]');await g.addStyleTag({content:st});
const pose=async(at_,zoom_,yaw_,pitch_)=>g.evaluate(([a,z,y,p])=>{goal=null;at=a;zoom=z;yaw=y;pitch=p},[at_,zoom_,yaw_,pitch_]);
const areaOf=id=>g.evaluate(id=>{paint.fill(0);lit1=null;areas='none';for(const h of spots())if(h.id===id){paint.set(h.mask);skinDirty=true}return paint.reduce((a,x)=>a+x,0)},id);
const two=async(n,a,b)=>{const p=[];for(const [i,v] of [a,b].entries()){await pose(...v);await g.waitForTimeout(500);p.push((await g.locator('#stage').screenshot()).toString('base64'))}const w=await b_(p);require('fs').writeFileSync(`${out}/${n}.png`,w)};
const b_=async p=>{const t=await b.newPage({viewport:{width:1000,height:500},deviceScaleFactor:2});await t.setContent(`<body style="margin:0;display:flex;background:#fff">${p.map(x=>`<img style="width:500px;height:500px;object-fit:cover" src="data:image/png;base64,${x}">`).join('')}</body>`);const r=await t.screenshot();await t.close();return r};
console.log(await areaOf('n7|L'));await two('skin_1',[[.36,.86,.04],.17,.1,0],[[.36,.86,.04],.17,Math.PI+.1,0]);
console.log(await areaOf('n9|R'));await two('skin_2',[[-.03,.72,0],.48,.45,0],[[-.03,.72,0],.48,1.25,0]);
console.log(await areaOf('hand|R'));await two('skin_3',[[-.36,.86,.04],.17,-.1,0],[[-.36,.86,.04],.17,Math.PI-.1,0]);
console.log(await areaOf('stocking0.3'));await two('skin_4',[[0,.35,0],.42,.35,.05],[[0,.35,0],.42,Math.PI+.35,.05]);
// ---- the map of the roots with names
await g.evaluate(()=>{paint.fill(0);areas='root';lit1=null;skinDirty=true});
for(const [n,y] of [['roots_front',0],['roots_back',Math.PI]]){await pose([0,.88,0],.98,y,0);await g.waitForTimeout(700);await g.evaluate(y=>{const bn=new Int8Array(b8(D.body.n).buffer);document.querySelectorAll('.lab').forEach(e=>e.remove());const F=y?-1:1;SK.roots.forEach((name,k)=>{if(!k)return;const s=/^T([3579]|11)$/.test(name)?-1:1,l=[];let all=0;for(let i=0;i<SK.root.length;i++)if(SK.root[i]===k&&SP[3*i]*s>0){all++;if(bn[3*i+2]*F>70)l.push(i)}if(l.length<12||l.length<.16*all||(F<0&&/^L[34]$/.test(name)))return;const c=[0,1,2].map(j=>l.reduce((a,i)=>a+SP[3*i+j],0)/l.length),m=l.reduce((a,i)=>{const d=(SP[3*i]-c[0])**2+(SP[3*i+1]-c[1])**2;return d<a[0]?[d,i]:a},[9,0])[1],q=window.__pose([SP[3*m],SP[3*m+1],SP[3*m+2]]),e=document.createElement('span');e.className='lab';e.textContent=name;stage.append(e);e.style.transform=`translate(${q[0]-e.offsetWidth/2}px,${q[1]-7}px)`})},y);await shot(n,[.2,0,.6,1])}
}
// ---- the arteries: the side of the brain where the damage is best seen
if(only!=='body'){await g.evaluate(()=>document.querySelectorAll('.lab').forEach(e=>e.remove()));await g.addStyleTag({content:st+'.tag{display:none!important}'});await g.click('#tabs [data-k=ves]');await g.waitForTimeout(1500);
for(const [k,l] of Object.entries({mca:'side',mca_sup:'side',mca_inf:'side',aca:'inner',pca:'inner',ica:'inner',lac:'inner',border:'top',basilar:'low',pica:'low'})){await g.selectOption('#ves_pick',k);if(k!=='basilar')await g.click('#ves_side [data-k=L]');await g.click(`#ves_look [data-k=${l}]`);await shot('ves_'+k,[0,.16,.69,.68])}}
console.log(errs);await b.close()})()
