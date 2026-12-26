// Browser check of the large alarm line on the live page (increments 166 and 168). DIR: pages made by scripts/alarm_bar_pages.py.
//   NODE_PATH=$(npm root -g) node scripts/check_alarm_bar.js <DIR> [folder for screenshots]
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const dir = path.resolve(process.argv[2]), shots = process.argv[3], bad = [], base = 'http://live.test/';
(async () => {
  const b = await chromium.launch(), want = (ok, what) => { if (!ok) bad.push(what); };
  // server: what state.json answers (null: no answer); the page is served from the file
  const open = async (name, { width = 1280, late = 2, server = null, hash = '' } = {}) => {
    const body = fs.readFileSync(`${dir}/${name}.html`, 'utf8'), at = +/"at": ?([\d.]+)/.exec(body)[1], s = { server, reloads: 0 };
    const p = await (await b.newContext({ viewport: { width, height: 900 }, deviceScaleFactor: 2 })).newPage(); p.on('pageerror', e => bad.push(name + ': ' + e));
    await p.route(base + '**', r => r.request().url().includes('state.json') ? (s.server ? r.fulfill({ json: s.server }) : r.abort()) : (s.reloads++, r.fulfill({ body, contentType: 'text/html; charset=utf-8' })));
    await p.clock.install({ time: (at + late) * 1000 }); await p.goto(base + 'frame' + hash); await p.waitForTimeout(200);
    return Object.assign(p, { s, bar: () => p.locator('#alarmbar').innerText(), cls: () => p.getAttribute('#alarmbar', 'class') });
  };
  const shot = async (p, n) => shots && p.screenshot({ path: `${shots}/${n}.png` });
  // increment 168: the sign of a risen heart rate, in the line and in the table of alarms
  const sign = async p => ({ line: await p.locator('#alarmbar .hrup').allInnerTexts(), rows: await p.locator('#alt tr.al .hrchip').count() });
  const checks = {
    async quiet() { const p = await open('quiet'), t = await p.bar(); want(/^Тревог нет: последние 5 мин\s+Отсутствие тревоги приступ не исключает\.$/.test(t), 'quiet: ' + t); want(!/red|warn/.test(await p.cls()), 'quiet is coloured'); await shot(p, 'quiet'); },
    async seizure() { for (const width of [390, 1280]) { const p = await open('seizure', { width }), t = await p.bar(); want(/^Возможный приступ · 10 с назад\s/.test(t) && !t.includes('Пульс подскочил:') && /таких тревог за 10 мин: 2/i.test(t) && t.includes('не диагноз'), 'seizure: ' + t);
      want(/red/.test(await p.cls()), 'seizure is not red');
      const g = await sign(p); want(g.line.length === 1 && /^↑ Пульс тоже подскочил: 72 → 11\d$/.test(g.line[0]) && g.rows >= 1, 'no sign of the pulse ' + width + ': ' + JSON.stringify(g)); want(await p.evaluate(() => document.querySelector('#alarmbar').getBoundingClientRect().top <= (document.querySelector('#streambar')?.getBoundingClientRect().bottom || 0) + 1 && document.querySelector('#alarmbar').scrollWidth <= innerWidth), 'bar not at the top or too wide');
      await shot(p, 'seizure_' + width); await p.evaluate(() => scrollTo(0, 1500)); want(await p.evaluate(() => Math.abs(document.querySelector('#alarmbar').getBoundingClientRect().top) <= 1), 'bar scrolls away ' + width);
      for (const l of ['uz', 'ru']) { await p.locator('#glang button', { hasText: l.toUpperCase() }).click(); want(!/undefined|null|NaN|\{/.test(await p.bar()), 'unfilled text ' + l); if (l === 'uz') want(/Tutqanoq/.test(await p.bar()) && /Puls ham oshdi: 72/.test((await sign(p)).line[0] || ''), 'no Uzbek'); } } },
    async flat() { const p = await open('flat'), t = await p.bar(), g = await sign(p); want(/^Возможный приступ/.test(t) && t.includes('не подскочил') && t.includes('приступ это не исключает') && /red/.test(await p.cls()) && !g.line.length && !g.rows, 'flat pulse: ' + t + JSON.stringify(g)); },
    async status() { const p = await open('status'), t = await p.bar(), g = await sign(p); want(/эпилептический статус/i.test(t) && !g.line.length && !g.rows, 'status: ' + t + JSON.stringify(g)); },
    async both() { const p = await open('both'), t = await p.bar(); want(/^Возможный приступ · 2 мин назад/.test(t) && t.includes('ещё: Похоже на периодические разряды, 30 с назад') && /red/.test(await p.cls()) && (await sign(p)).line.length === 1, 'a milder alarm hides the seizure: ' + t); },
    async mild() { const p = await open('mild'); want(/^Похоже на периодические разряды · 30 с назад/.test(await p.bar()) && /warn/.test(await p.cls()), 'mild: ' + await p.bar()); },
    async old() { const p = await open('old'), t = await p.bar(); want(/^Последняя тревога: Возможный приступ · 11 мин назад/.test(t) && !(await sign(p)).line.length && !/red|warn/.test(await p.cls()) && t.includes('Тревог о приступе с начала записи: 2.'), 'old: ' + t); await shot(p, 'old'); },
    async over() { const p = await open('over'), t = await p.bar(); want(/^Запись окончена\.\s+Тревог о приступе с начала записи: 2\./.test(t) && !(await sign(p)).line.length && await p.locator('#barlive').count() === 0, 'over: ' + t); },
    async gap() { const p = await open('gap'); want(/Данные ненадёжны/.test(await p.bar()) && /warn/.test(await p.cls()), 'gap: ' + await p.bar()); },
    async lost() { const p = await open('quiet', { late: 90 }), t = await p.bar(); want(/^Данные не поступают 1 мин: тревоги сейчас не работают/.test(t) && !t.includes('Тревог нет') && /red/.test(await p.cls()), 'lost: ' + t); await shot(p, 'lost'); },
    async lostSeizure() { const p = await open('seizure', { late: 90 }), t = await p.bar(); want(/^Данные не поступают/.test(t) && t.includes('Пульс подскочил: 72') && !(await sign(p)).line.length, 'lost with a seizure: ' + t); },
    async traces() {                                                             // the button: real traces of the alarm on the screen, and the page stays there
      const p = await open('seizure', { server: { t_end_s: 1005, n_alarms: 2, n_seizure: 2 } }); await p.click('#barshow'); await p.waitForTimeout(100);
      const seen = () => p.evaluate(() => { const c = document.querySelector('#raw'), r = c.getBoundingClientRect(), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let gray = 0, n = 0; for (let i = 3; i < d.length; i += 40) { n++; if (d[i] > 40 && d[i] < 52) gray++; } return { visible: r.top < innerHeight && r.bottom > 0, gray: gray / n, w: +document.querySelector('#slider').value }; });
      const v = await seen(); want(v.visible && v.w === 96 && v.gray < .02, 'no traces at the alarm: ' + JSON.stringify(v)); await shot(p, 'traces');
      const n = p.s.reloads; await p.clock.runFor(12000); await p.waitForTimeout(200); want(p.s.reloads === n && (await seen()).w === 96, 'the page jumps away from the alarm'); want((await p.bar()).includes('Экран на паузе. Новых тревог нет.'), 'pause: ' + await p.bar()); },
    async pause() {                                                              // an alarm raised while somebody looks back
      const p = await open('quiet', { server: { t_end_s: 305, n_alarms: 0, n_seizure: 0 } }); await p.evaluate(() => { const s = document.querySelector('#slider'); s.value = 3; s.dispatchEvent(new Event('input')); }); await p.waitForTimeout(150);
      want((await p.bar()).includes('Новых тревог нет') && await p.textContent('#livepulse') === 'Пульс: экран на паузе', 'paused: ' + await p.bar());
      p.s.server = { t_end_s: 340, n_alarms: 1, n_seizure: 1 }; await p.clock.runFor(5500); await p.waitForTimeout(200); await p.clock.runFor(5500); await p.waitForTimeout(200);
      want(/^Новая тревога, пока экран на паузе/.test(await p.bar()) && !(await p.bar()).includes('Тревог нет') && /red/.test(await p.cls()), 'new alarm in the pause is not told: ' + await p.bar()); await shot(p, 'pause');
      p.s.server = null; await p.clock.runFor(5500); await p.waitForTimeout(200); want((await p.bar()).includes('новые тревоги здесь не видны'), 'no answer of the server is not told: ' + await p.bar());
      const n = p.s.reloads; await p.click('#barlive'); await p.waitForTimeout(400); want(p.s.reloads === n + 1 && !(await p.bar()).includes('пауз'), 'no way back to the live page: ' + await p.bar()); },
  };
  await Promise.all(Object.entries(checks).map(([k, f]) => f().catch(e => bad.push(k + ': ' + e))));
  await b.close(); console.log(bad.length ? bad.join('\n') : 'alarm bar ok'); process.exit(bad.length ? 1 : 0);
})();
