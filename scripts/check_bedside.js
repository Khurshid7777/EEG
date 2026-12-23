// Browser check of the bedside checks. A: page with a mark at O1, failed mark at O2, marks at Cz and over the whole head; B: another page.
//   NODE_PATH=$(npm root -g) node scripts/check_bedside.js <A/case.html> <B/case.html> [screenshot]
const { chromium } = require('playwright');
const [A, B] = [2, 3].map(i => 'file://' + require('path').resolve(process.argv[i])), shot = process.argv[4], bad = [];
(async () => {
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const want = (ok, what) => { if (!ok) bad.push(what); };
  const open = async (c, url) => { const p = await c.newPage(); p.on('pageerror', e => bad.push(String(e))); p.on('console', m => m.type() === 'error' && bad.push(m.text())); p.on('dialog', d => d.accept()); await p.goto(url); return p; };
  const zone = async (p, z) => { if (await p.locator('#brain').isVisible()) await p.click('#flat'); await p.locator(`[data-zone="${z}"]`).click(); };
  const mark = async (p, z, test, m) => { await zone(p, z); await p.click(`[data-test="${test}"] [data-mark="${m}"]`); return p.textContent(`[data-test="${test}"]`); };
  const c = await b.newContext({ viewport: { width: 390, height: 900 }, reducedMotion: 'reduce' }), p = await open(c, A);
  const says = async (z, t, m, text) => { const got = await mark(p, z, t, m); want(got.includes(text), `${z} ${t} ${m}: expected "${text}"`); };
  want((await p.textContent('#exam-summary')).includes('ещё не отмечены'), 'empty summary');
  await says('occipital_L', 'count_fingers', 'impaired', 'Совпадает по зоне. Диагноз это не подтверждает. Надёжность отметки: не проверено. Проверено место (затылок), а не сторона');
  await says('occipital_L', 'both_sides_at_once', 'preserved', 'Это не подтверждает и не отменяет отметку');
  await says('occipital_R', 'count_fingers', 'impaired', 'Отметка ненадёжна, совпадением не считать');
  await says('central_L', 'arm_drift', 'impaired', 'Связь с ЭЭГ не доказана, сопоставление не делаем');
  want((await p.textContent('#zone')).includes('Связь этой зоны с ЭЭГ не доказана'), 'zone without a proven centre must say so');
  const sum = await p.textContent('#exam-summary');
  want(sum.includes('нарушено: 3') && sum.includes('сохранено: 1') && /Не проверено: \d+/.test(sum) && !sum.includes('Все пробы сохранены'), 'summary: ' + sum);
  want(sum.includes('Отдельно, совпадением по зоне не считаются'), 'whole-head and midline marks not listed apart');
  if (shot) await p.screenshot({ path: shot, fullPage: true });
  await p.reload(); want((await p.textContent('#exam-summary')).includes('нарушено: 3'), 'marks lost on reload');
  const q = await open(c, B); want((await q.textContent('#exam-summary')).includes('ещё не отмечены'), 'marks of one page appear on another');
  await zone(q, 'occipital_L'); await q.click('[data-test="count_fingers"] [data-mark="impaired"]'); want((await q.textContent('[data-test="count_fingers"]')).includes('Это не исключает поражения; осмотр важнее'), 'quiet zone text');
  await q.click('[data-test="count_fingers"] [data-mark="preserved"]'); want((await q.textContent('[data-test="count_fingers"]')).includes('отметок ЭЭГ в зоне нет'), 'quiet and preserved text');
  await p.emulateMedia({ media: 'print' }); want(await p.locator('#exam-summary').isVisible() && !(await p.locator('#exam-clear').isVisible()), 'print'); await p.emulateMedia({ media: 'screen' });
  await p.click('#exam-clear'); want((await p.textContent('#exam-summary')).includes('ещё не отмечены'), 'clear'); await p.reload(); want((await p.textContent('#exam-summary')).includes('ещё не отмечены'), 'cleared marks came back');
  await q.reload(); want((await q.textContent('#exam-summary')).includes('сохранено: 1'), 'clearing one page cleared another');
  await q.evaluate(() => { for (const x of C.cortex.tests) marksOf[x.key] = 'preserved'; keep(); }); await q.reload(); want((await q.textContent('#exam-summary')).includes('Все пробы сохранены'), 'all preserved');
  await zone(q, 'frontal_L'); await q.click('[data-test="sequence"] [data-mark="untested"]'); want(!(await q.textContent('#exam-summary')).includes('Все пробы сохранены'), 'claims all preserved with one unchecked');
  const d = await b.newContext({ reducedMotion: 'reduce' }); await d.addInitScript(() => Object.defineProperty(window, 'localStorage', { get() { throw new Error('denied'); } }));
  const r = await open(d, A); await mark(r, 'occipital_L', 'count_fingers', 'impaired'); const t = await r.textContent('#exam-summary'); want(t.includes('нарушено: 1') && t.includes('не сохранятся после закрытия'), 'without storage: ' + t);
  await b.close(); console.log(bad.length ? bad.join('\n') : 'bedside ok'); process.exit(bad.length ? 1 : 0);
})().catch(e => { console.log(bad.join('\n'), String(e)); process.exit(1); });
