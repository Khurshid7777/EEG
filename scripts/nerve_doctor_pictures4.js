// Frames of the film for the fourth doctor's sheet: node scripts/nerve_doctor_pictures4.js docs/brain_film.html OUT_DIR
const {chromium}=require('playwright'),path=require('path');(async()=>{const [page,out]=process.argv.slice(2),b=await chromium.launch({args:['--use-gl=swiftshader','--enable-webgl','--ignore-gpu-blocklist']}),errs=[];
const g=await b.newPage({viewport:{width:1000,height:1100},deviceScaleFactor:2,reducedMotion:'reduce'});g.on('pageerror',e=>errs.push(String(e)));await g.goto('file://'+path.resolve(page));await g.waitForTimeout(900);
for(const k of ['blink','alpha','seizure','spike']){await g.click(`#clips [data-k=${k}]`);if(k==='alpha'||k==='spike')await g.evaluate(t=>{T=t;dirty=true},k==='alpha'?8.6:4.08);await g.waitForTimeout(700);await g.locator('#stage').screenshot({path:`${out}/f_${k}.png`});await g.locator('#tr').screenshot({path:`${out}/t_${k}.png`})}
console.log(errs);await b.close()})()
