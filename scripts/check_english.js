// English mode of a case page shows no Russian or Uzbek, apart from what the page itself announces as Russian:
//   NODE_PATH=$(npm root -g) node scripts/check_english.js <case.html>... [--shot prefix]
// Every zone, view and mark is opened, so hidden texts are read too. Allowed: the language buttons, typed symptoms and their notes,
// and (old results) a text that the page labels as having no English version.
const { chromium } = require('playwright');
(async () => {
  const args = process.argv.slice(2), at = args.indexOf('--shot'), shot = at < 0 ? null : args.splice(at, 2)[1];
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), bad = [];
  const uz = /[‘ʻ]|\b(va|emas|bilan|uchun|topilma|yozuv|soha|tekshirilmagan)\b/i;
  await Promise.all(args.map(async file => {
    const p = await b.newPage({ viewport: { width: 390, height: 900 } });
    p.on('pageerror', e => bad.push(`${file}: ${e}`));
    await p.goto('file://' + require('path').resolve(file));
    await p.click('#lang [lang=en]');
    const scan = async where => {
      const found = await p.evaluate(() => {
        const typed = [];
        for (const r of (C.clinic && C.clinic.rows) || []) typed.push(r.symptom, r.note);
        for (const z of (C.map && C.map.zones) || []) for (const e of z.expected) typed.push(e.symptom);
        const noEn = [...C.critical.map(c => c.text), C.verdict, C.verdict_basis].filter(x => x && !x.en).map(x => x.ru);
        const out = [], w = document.createTreeWalker(document.getElementById('app'), NodeFilter.SHOW_TEXT);
        const clean = s => { for (const t of typed.concat(noEn).filter(Boolean).sort((a, b) => b.length - a.length)) s = s.split(t).join(''); return s };
        while (w.nextNode()) if (!w.currentNode.parentElement.closest('#lang,#licenses')) out.push(clean(w.currentNode.data));
        for (const e of document.querySelectorAll('[aria-label],[title]')) out.push(clean(e.getAttribute('aria-label') || ''), clean(e.title || ''));
        return out.concat(document.title);
      });
      for (const s of found) if (/[А-Яа-яЁё]/.test(s) || uz.test(s) || /undefined|\{opp\}/.test(s)) bad.push(`${file} ${where}: ${s.slice(0, 120)}`);
    };
    await scan('start');
    if ((await p.getAttribute('html', 'lang')) !== 'en') bad.push(`${file}: html lang`);
    if (!(await p.textContent('#app')).includes('the English text has not been checked')) bad.push(`${file}: no notice`);
    const old = await p.evaluate(() => [...C.critical.map(c => c.text), C.verdict].filter(x => x && !x.en).length);
    const said = (await p.textContent('#app')).split('There is no English version of this text').length - 1;
    if (old !== said) bad.push(`${file}: ${old} texts without English, ${said} notices`);
    for (const m of ['anatomy', 'eeg']) if (await p.locator(`[data-mode=${m}]`).count()) { await p.click(`[data-mode=${m}]`); await scan(m) }
    if (shot) await p.screenshot({ path: `${shot}_${args.indexOf(file)}.png`, fullPage: true });
    if (await p.locator('#flat').count()) await p.click('#flat');
    for (const mark of ['impaired', 'preserved']) for (const z of await p.locator('[data-zone]').all()) {
      await z.click(); const id = await z.getAttribute('data-zone');
      for (const x of await p.locator(`#zone [data-mark=${mark}]`).all()) await x.click();
      await scan(`${id} ${mark}`);
    }
    await p.close();
  }));
  await b.close();
  console.log(bad.length ? [...new Set(bad)].slice(0, 20).join('\n') : `english ok (${args.length} pages)`);
  process.exit(bad.length ? 1 : 0);
})();
