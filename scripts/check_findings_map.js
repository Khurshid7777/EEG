// Browser check of the head map on a case page:  NODE_PATH=$(npm root -g) node scripts/check_findings_map.js <case.html> [screenshot prefix]
const { chromium } = require('playwright');
(async () => {
  const file = require('path').resolve(process.argv[2]), shot = process.argv[3];
  const b = await chromium.launch(), bad = [];
  for (const w of [390, 1280]) {
    const p = await b.newPage({ viewport: { width: w, height: 900 } });
    p.on('console', m => m.type() === 'error' && bad.push(`${w}: ${m.text()}`));
    p.on('pageerror', e => bad.push(`${w}: ${e}`));
    await p.goto('file://' + file);
    if (await p.locator('#flat').count()) await p.click('#flat');
    const n = await p.locator('[data-zone]').count();
    if (n !== 10) bad.push(`${w}: ${n} zones`);
    else {
      await p.locator('[data-zone="central_L"]').click();
      const text = await p.textContent('#zone');
      if (!text.includes('Центр слева')) bad.push(`${w}: panel not filled`);
      for (const [g, name] of [['uz', 'Markaz chapda'], ['en', 'Left central'], ['ru', 'Центр слева']]) {
        await p.click(`#lang [lang=${g}]`);
        if (!(await p.textContent('#zone')).includes(name)) bad.push(`${w}: selection lost on switch to ${g}`);
      }
    }
    const wide = await p.locator('#zone [data-compact]').count();
    if (wide && (await p.locator('#zone [data-compact] .k').count())) bad.push(`${w}: whole-head findings are not compact`);
    const sw = await p.evaluate(() => document.documentElement.scrollWidth);
    if (sw > w) bad.push(`${w}: horizontal scroll ${sw}`);
    if (shot) await p.screenshot({ path: `${shot}_${w}.png`, fullPage: true });
    await p.close();
  }
  await b.close();
  console.log(bad.length ? bad.join('\n') : 'map ok');
  process.exit(bad.length ? 1 : 0);
})();
