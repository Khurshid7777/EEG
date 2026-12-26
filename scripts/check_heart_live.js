// Browser check of the heart rate on the live page (increment 165). DIR: pages made by LiveView: calm.html, alarm.html (reminders of a seizure, one still open),
// done.html (recording over) and their data. NODE_PATH=$(npm root -g) node scripts/check_heart_live.js <DIR> [folder for screenshots]
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const dir = path.resolve(process.argv[2]), shots = process.argv[3], bad = [];
(async () => {
  const b = await chromium.launch(), want = (ok, what) => { if (!ok) bad.push(what); };
  const open = async (name, width, late = 0) => {
    const p = await (await b.newContext({ viewport: { width, height: 900 }, deviceScaleFactor: 2 })).newPage(); p.on('pageerror', e => bad.push(name + ': ' + e));
    const at = +/"at": ?([\d.]+)/.exec(fs.readFileSync(`${dir}/${name}`, 'utf8'))[1];
    await p.clock.setFixedTime((at + late) * 1000); await p.goto(`file://${dir}/${name}`); await p.waitForTimeout(300); return p;
  };
  await Promise.all([[390, 'alarm.html'], [1280, 'alarm.html'], [1280, 'calm.html']].map(async ([w, name]) => {
    const p = await open(name, w, 2), t = await p.textContent('#livepulse');
    want(/^Пульс \d+ · обычно \d+$/.test(t), name + ' pulse now: ' + t);
    want(await p.evaluate(() => { const r = document.querySelector('#livepulse').getBoundingClientRect(); return r.left >= 0 && r.right <= innerWidth; }), 'pulse outside the screen ' + w);
    if (name === 'alarm.html') { const rows = (await p.locator('#alt tr').allInnerTexts()).map(r => r.split('\t').pop()); want(/^\d+ → \d+ ↑$/.test(rows[1]), 'no rise at the alarm: ' + rows); console.log(w, t, JSON.stringify(rows)); }
    if (shots) await p.screenshot({ path: `${shots}/live_${name.split('.')[0]}_${w}.png` });
  }));
  const lost = await open('alarm.html', 1280, 60); want((await lost.textContent('#livepulse')) === 'Пульс: данные не поступают', 'an old number is shown as the rate now');
  const done = await open('done.html', 1280, 5); want(await done.locator('#livepulse').count() === 0, 'rate "now" on a recording that is over');
  await b.close(); console.log(bad.length ? bad.join('\n') : 'live heart ok'); process.exit(bad.length ? 1 : 0);
})();
