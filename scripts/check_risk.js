// Browser check of the 2HELPS2B block. A: adult page with marks (LPD 2.4 Hz on the left, a sharp discharge); B: adult page without marks; C: page of a child.
//   NODE_PATH=$(npm root -g) node scripts/check_risk.js <A/case.html> <B/case.html> <C/case.html> [folder for screenshots]
const { chromium } = require('playwright');
const [A, B, D] = [2, 3, 4].map(i => 'file://' + require('path').resolve(process.argv[i])), shots = process.argv[5], bad = [];
const POINTS = { lateral: 1, sporadic: 1, fast: 1, plus: 1, birds: 2, prior: 1 }, RISK = ['меньше чем у 5', 'примерно у 12', 'примерно у 27', 'примерно у 50', 'примерно у 73', 'примерно у 88', 'больше чем у 95', 'больше чем у 95'], SEEN = [4, 15, 34, 55, 75, 93, 93, 93];
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const want = (ok, what) => { if (!ok) bad.push(what); };
  const open = async (c, url) => { const p = await c.newPage(); p.on('pageerror', e => bad.push(String(e))); p.on('console', m => m.type() === 'error' && bad.push(m.text())); p.on('dialog', d => d.accept()); await p.goto(url); return p; };
  const say = (p, k, v) => p.click(`[data-risk="${k}"] [data-answer="${v}"]`);
  const c = await b.newContext({ viewport: { width: 390, height: 900 }, reducedMotion: 'reduce' }), p = await open(c, A);
  want(!(await p.evaluate(() => document.querySelector('#risk').open)), 'the block must start closed');
  const verdict = await p.textContent('#app > .box'); await p.click('#risk summary');
  want(await p.locator('[data-risk]').count() === 1 && await p.locator('#risk-result').count() === 0, 'questions shown before the patient is said to fit');
  await say(p, 'gate', 'no'); want((await p.textContent('#risk')).includes('балл не считаем') && await p.locator('[data-risk]').count() === 1, 'not fitting patient');
  await say(p, 'gate', 'yes'); want(await p.locator('[data-risk]').count() === 7, 'six questions expected');
  want(await p.locator('[data-risk] [data-answer="yes"][aria-pressed="true"]').count() === 1, 'a mark of the program answered a question');
  want((await p.textContent('#risk-result')).includes('Осталось ответить: 6'), 'six answers missing');
  const at = k => p.textContent(`[data-risk="${k}"]`);
  want((await at('fast')).includes('2.4 в секунду') && (await at('sporadic')).includes('проверку не прошло'), 'hints: ' + await at('sporadic'));
  want((await at('birds')).includes('не ищет') && (await at('plus')).includes('не ищет') && !(await at('prior')).includes('Программа'), 'features the program does not look for');
  // every one of the 64 sets of answers, through the page's own rule and text
  for (let m = 0; m < 64; m++) {
    const a = Object.fromEntries(Object.keys(POINTS).map((k, i) => [k, m >> i & 1 ? 'yes' : 'no'])), n = Object.keys(a).reduce((s, k) => s + (a[k] === 'yes' ? POINTS[k] : 0), 0);
    const text = await p.evaluate(a => { for (const k in a) marksOf['risk:' + k] = a[k]; keep(); render(); return document.querySelector('#risk-result').textContent; }, a);
    if (a.plus === 'yes' && a.lateral === 'no') want(text.includes('не сходятся') && !text.includes('Балл:'), `clash ${m}: ${text}`);
    else want(text.startsWith(`Балл: ${n} из 7`) && text.includes(`бывает ${RISK[n]}.`) && text.includes(`было ${SEEN[n]} из 100`) && text.includes(`не меньше ${n ? n > 1 ? 24 : 12 : 1} ч`) && text.includes(`у ${n === 1 ? 4 : 3} из 100`), `score ${m} (${n}): ${text}`);
    want(text.includes('считали вместе') === (n > 4 && !text.includes('не сходятся')), `counted together ${m}`);
    want(!/\{|undefined/.test(text), 'unfilled text ' + text);
  }
  await say(p, 'prior', 'none'); want((await p.textContent('#risk-result')).includes('Осталось ответить: 1'), 'taking an answer back');
  want(await p.evaluate(() => document.activeElement.dataset.answer) === 'none', 'the keyboard focus is lost after an answer');
  await say(p, 'prior', 'yes'); await p.reload(); want((await p.textContent('#risk-result')).startsWith('Балл: 7 из 7'), 'answers lost on reload');
  want(await p.textContent('#app > .box') === verdict, 'the conclusion changed');
  for (const [g, w] of [['en', 'Score: 7 of 7'], ['uz', 'Ball: 7 / 7'], ['ru', 'Балл: 7']]) { await p.click(`#lang [lang=${g}]`); want((await p.textContent('#risk-result')).startsWith(w), 'language ' + g); }
  want(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'page wider than a phone');
  if (shots) await p.locator('#risk').screenshot({ path: shots + '/risk_phone.png' });
  await p.emulateMedia({ media: 'print' });
  want(await p.locator('[data-risk="prior"] [data-answer="yes"]').isVisible() && !(await p.locator('[data-risk="prior"] [data-answer="no"]').isVisible()) && !(await p.locator('#risk-clear').isVisible()), 'print shows the chosen answer only'); await p.emulateMedia({ media: 'screen' });
  // marks of the bedside checks and answers of the score are erased separately
  if (await p.locator('#brain').isVisible()) await p.click('#flat'); await p.locator('[data-zone="occipital_L"]').click(); await p.click('[data-test="count_fingers"] [data-mark="impaired"]');
  await p.click('#exam-clear'); want((await p.textContent('#risk-result')).startsWith('Балл: 7'), 'erasing the marks of the checks erased the answers');
  await p.click('[data-test="count_fingers"] [data-mark="impaired"]'); await p.click('#risk-clear');
  want(await p.locator('#risk-result').count() === 0 && (await p.textContent('#exam-summary')).includes('нарушено: 1'), 'erasing the answers'); await p.reload(); want(await p.locator('#risk-result').count() === 0, 'erased answers came back');
  const q = await open(c, B); want(!(await q.evaluate(() => document.querySelector('#risk').open)), 'answers of one page opened another'); await q.click('#risk summary'); await say(q, 'gate', 'yes');
  want((await q.textContent('[data-risk="lateral"]')).includes('Это не ответ «нет»'), 'quiet text');
  if (shots) { await q.setViewportSize({ width: 1280, height: 900 }); await q.locator('#risk').screenshot({ path: shots + '/risk_wide.png' }); }
  const ch = await open(c, D); want(await ch.locator('#risk').count() === 0, 'a child got the score');
  await b.close(); console.log(bad.length ? bad.join('\n') : 'risk ok'); process.exit(bad.length ? 1 : 0);
})().catch(e => { console.log(bad.join('\n'), String(e)); process.exit(1); });
