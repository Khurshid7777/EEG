// Curves for the third doctor's sheet, taken from the page itself: node scripts/nerve_doctor_pictures3.js PAGE.html OUT_DIR
const {chromium}=require('playwright'),path=require('path');(async()=>{const [page,out]=process.argv.slice(2),b=await chromium.launch({args:['--use-gl=swiftshader','--enable-webgl','--ignore-gpu-blocklist']}),errs=[];
const g=await b.newPage({viewport:{width:1200,height:1000},deviceScaleFactor:2,reducedMotion:'reduce'});g.on('pageerror',e=>errs.push(String(e)));await g.goto('file://'+path.resolve(page));await g.waitForTimeout(900);await g.click('#tabs [data-k=enmg]');
// the words that name the answer are left out of the drawing of the stimulation
const take=async(id,n)=>{await g.waitForTimeout(150);await g.locator(id).screenshot({path:`${out}/${n}.png`})};
for(const [k,n,s,f] of [['sheath','ulnar','L','c_block'],['scatter','median','R','c_scatter'],['poly','fibular','R','c_weak'],['elbow','ulnar','L','c_elbow']]){await g.selectOption('#en_pre',k);await g.click(`#en_wn [data-k=${n}]`);await g.click(`#en_ws [data-k=${s}]`);await take('#en_svg',f)}
await g.selectOption('#en_pre','junction');await g.evaluate(()=>{document.querySelector('#en_rns text').textContent='Десять раздражений, три в секунду'});await take('#en_rns','c_rns');
await g.selectOption('#en_pre','ok');await g.evaluate(()=>{ev.effort=180;ewaves();const s=document.getElementById('en_rns');s.setAttribute('viewBox','235 0 125 84');s.querySelector('text').remove();s.querySelector('text').textContent='до и после усилия'});await take('#en_rns','c_effort');
for(const k of ['ok','neuro','myo','fresh','fasc','myot']){await g.click(`#en_kind [data-k=${k}]`);await take('#en_canvas','c_'+k)}
console.log(errs);await b.close()})()
