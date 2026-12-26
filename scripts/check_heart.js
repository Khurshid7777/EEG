// Browser check of the heart rate (increment 163). DIR: outputs of an adult half-hour recording with an ECG and a marked seizure; OLD: case page without an ECG.
//   NODE_PATH=$(npm root -g) node scripts/check_heart.js <DIR> <OLD/case.html> [folder for screenshots]
const { chromium } = require('playwright'), path = require('path');
const dir = path.resolve(process.argv[2]), old = 'file://' + path.resolve(process.argv[3]), shots = process.argv[4], bad = [];
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), want = (ok, what) => { if (!ok) bad.push(what); };
  const open = async (width, url) => { const p = await (await b.newContext({ viewport: { width, height: 900 }, deviceScaleFactor: 2, reducedMotion: 'reduce' })).newPage(); p.on('pageerror', e => bad.push(String(e))); await p.goto(url); return p; };
  await Promise.all([390, 1280].map(async width => {
    const p = await open(width, 'file://' + dir + '/case.html');
    const box = await p.textContent('#heart'), page = await p.textContent('#app');
    want(/Обычно \d+ ударов в минуту, от \d+ до \d+\. ЭКГ читается \d+% времени/.test(box), 'summary: ' + box);
    want(/Подскочил у 1 из 1, например с \d+ до \d+ ударов/.test(page) && page.includes('довод за приступ, но не доказательство'), 'no sentence at the seizure');
    want(await p.locator('#heart svg rect').count() > 100, 'no row drawn');
    want(await p.locator('#heart [data-mark]').count() === 1 && box.includes('Пунктир'), 'seizure mark missing on the row');
    want(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'page wider than the screen ' + width);
    if (shots) { await p.locator('#heart').screenshot({ path: `${shots}/heart_${width}.png` }); await p.locator('.box', { hasText: 'Пульс рядом с этими отметками' }).last().screenshot({ path: `${shots}/card_${width}.png` }); }
    for (const g of ['uz', 'en']) { await p.click(`#lang [lang=${g}]`); const t = await p.textContent('#app'); want(!/\{\w+\}|undefined/.test(t), 'unfilled text ' + g); }
  }));
  const q = await open(1280, 'file://' + dir + '/regional_view.html'); await q.waitForTimeout(500);
  want((await q.textContent('#ampnote')).includes('Пульс, уд/мин'), 'no pulse note in the viewer');
  if (shots) await q.locator('#tl').screenshot({ path: `${shots}/viewer.png` });
  const o = await open(1280, old); want(await o.locator('#heart').count() === 0 && !(await o.textContent('#app')).includes('Пульс рядом'), 'pulse shown without an ECG');
  await b.close(); console.log(bad.length ? bad.join('\n') : 'heart ok'); process.exit(bad.length ? 1 : 0);
})();
