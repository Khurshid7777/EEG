// Browser check of the rotating brain on a case page with electrodes and a mark at O1:
//   NODE_PATH=$(npm root -g) node scripts/check_brain3d.js <case.html> [screenshot prefix]
const { chromium } = require('playwright');
const file = 'file://' + require('path').resolve(process.argv[2]), shot = process.argv[3], bad = [];
const GL = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'];
(async () => {
  const b = await chromium.launch({ args: GL });
  const open = async (w, opt = {}, init) => {
    const c = await b.newContext({ viewport: { width: w, height: 900 }, reducedMotion: 'reduce', ...opt }), p = await c.newPage();
    p.on('console', m => m.type() === 'error' && bad.push(`${w}: ${m.text()}`)); p.on('pageerror', e => bad.push(`${w}: ${e}`));
    if (init) await p.addInitScript(init);
    await p.goto(file); return p;
  };
  const want = (ok, what) => { if (!ok) bad.push(what); };
  const view = async (p, v) => { await p.click(`[data-view="${v}"]`); await p.waitForFunction(() => BRAIN.settled()); return p.evaluate(() => BRAIN.where()); };
  const hit = async (p, name) => { const [x, y] = (await p.evaluate(() => BRAIN.where()))[name], r = await p.locator('#brain canvas').boundingBox(); await p.mouse.click(r.x + x, r.y + y); };
  const main = async w => {
    const p = await open(w);
    want(await p.locator('#brain').isVisible() && !(await p.locator('svg.head').isVisible()), `${w}: brain should show, flat map hide`);
    await p.click('[data-mode="eeg"]');
    // sides: every view, by electrodes that must be seen from there
    const T = { left: q => q.F7[0] < q.T5[0] && !q.F8, right: q => q.F8[0] > q.P4[0] && !q.F7, top: q => q.F3[0] < q.F4[0] && q.Fz[1] < q.Pz[1], front: q => q.Fp1[0] > q.Fp2[0] && !q.O1, back: q => (q.O1 || q.P3)[0] < (q.O2 || q.P4)[0] && !q.Fp1 };
    for (const v in T) { const q = await view(p, v); let ok = false; try { ok = T[v](q); } catch (e) {} want(ok, `${w}: ${v} view: ${JSON.stringify(q)}`); if (shot) await p.locator('#map').screenshot({ path: `${shot}_${w}_${v}.png` }); }
    // a click on the brain picks the zone the flat map picks
    await view(p, 'left'); await hit(p, 'T3'); const three = await p.textContent('#zone b'); await p.click('#flat');
    want(await p.locator('svg.head').isVisible() && !(await p.locator('#brain').isVisible()), `${w}: flat map button`);
    await p.locator('[data-zone="temporal_L"]').click(); want(three === await p.textContent('#zone b'), `${w}: brain picked ${three}`);
    await p.click('#lang [lang=uz]'); want((await p.textContent('#zone b')) === 'Chakka chapda', `${w}: selection lost on language switch`); await p.click('#lang [lang=ru]'); await p.click('#flat');
    // the mark colours its zone in EEG mode only
    const px = async () => { await view(p, 'back'); const png = (await p.locator('#brain canvas').screenshot()).toString('base64');
      return p.evaluate(async png => { const im = new Image(); im.src = 'data:image/png;base64,' + png; await im.decode(); const t = document.createElement('canvas'); t.width = t.height = 200; const x = t.getContext('2d'); x.drawImage(im, 0, 0, 200, 200); const d = x.getImageData(0, 0, 200, 200).data; let blue = 0; for (let i = 0; i < d.length; i += 4) if (d[i + 2] > d[i] + 40 && d[i + 1] > d[i]) blue++; return blue; }, png); };
    const eeg = await px(); await p.click('[data-mode="anatomy"]');
    const plain = await px(); want(eeg > 300 && eeg > 3 * plain, `${w}: marked zone not coloured (${eeg} against ${plain})`);
    const q = await view(p, 'back'); want(Object.keys(q).includes('✓ Зрение'), `${w}: confirmed centre not labelled: ${Object.keys(q)}`);
    if (shot) await p.locator('#map').screenshot({ path: `${shot}_${w}_anatomy.png` });
    const names = Object.keys(await view(p, 'left')); for (const n of ['✕ Движения', 'Брока (речь)', 'Вернике (понимание)*']) want(names.includes(n), );
    want((await p.locator('#map .col .sw').count()) === 8, );
    if (shot) await p.locator('#map').screenshot({ path: `${shot}_${w}_centres.png` });
    // a smoothed edge would read as a zone number strictly between its two neighbours (1 and 9 give 5); a thin real strip does not
    const odd = await p.evaluate(() => { if (!BRAIN.zoneAt) return ['no exact picking']; const n = document.querySelector('#brain canvas').clientWidth, bad = []; for (let y = 5; y < n; y += 9) for (let x = 5; x < n; x += 9) { const z = BRAIN.zoneAt(x, y); if (z < 0) continue; const q = [[-2, 0], [2, 0], [0, -2], [0, 2]].map(([a, b]) => BRAIN.zoneAt(x + a, y + b)); if (!q.includes(z) && Math.min(...q) < z && z < Math.max(...q)) bad.push([x, y, z, q]); } return bad; });
    want(!odd.length, `${w}: a click at an edge picks a zone that is not there: ${JSON.stringify(odd)}`);
    want((await p.evaluate(() => document.documentElement.scrollWidth)) <= w, `${w}: horizontal scroll`);
    want((await p.textContent('#map')).includes('не МРТ пациента и не место источника'), `${w}: caption missing`);
    const y0 = await p.evaluate(() => [BRAIN.spinning(), JSON.stringify(BRAIN.where())]); await p.waitForTimeout(300);
    want(!y0[0] && y0[1] === await p.evaluate(() => JSON.stringify(BRAIN.where())), `${w}: moves although reduced motion is asked`);
    await p.emulateMedia({ media: 'print' }); want(await p.locator('svg.head').isVisible() && !(await p.locator('#brain').isVisible()), `${w}: print should use the flat map`);
    await p.context().close();
  };
  const none = async () => { const p = await open(1280, {}, () => { const g = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (k, ...a) { return k === 'webgl2' ? null : g.call(this, k, ...a); }; });
    want(await p.locator('svg.head').isVisible() && !(await p.locator('#brain').count()) && (await p.locator('[data-test]').count()) > 0, 'no WebGL: flat map and checks expected'); await p.context().close(); };
  const lost = async () => { const p = await open(1280); await p.evaluate(() => document.querySelector('#brain canvas').getContext('webgl2').getExtension('WEBGL_lose_context').loseContext()); await p.waitForTimeout(300);
    want(await p.locator('svg.head').isVisible() && !(await p.locator('#brain').count()), 'lost context: flat map expected'); await p.context().close(); };
  const spin = async () => { const p = await open(1280, { reducedMotion: 'no-preference' }); const a = await p.evaluate(() => JSON.stringify(BRAIN.where())); await p.waitForTimeout(500);
    want(a !== await p.evaluate(() => JSON.stringify(BRAIN.where())), 'does not rotate'); await p.click('#spin'); want(!(await p.evaluate(() => BRAIN.spinning())), 'rotation cannot be stopped'); await p.context().close(); };
  await Promise.all([main(390), main(1280), none(), lost(), spin()]).catch(e => bad.push(String(e)));
  await b.close(); const out = bad.filter(Boolean); console.log(out.length ? out.join('\n') : 'brain ok'); process.exit(out.length ? 1 : 0);
})();
