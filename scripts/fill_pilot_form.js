// Fills the blinded pilot form in a real browser and saves the CSV it exports (rehearsal only; a doctor does this in the pilot).
// node scripts/fill_pilot_form.js FORM.html ANSWERS.json OUT.csv     ANSWERS: {"P0001": {"conclusion": "normal", "epileptiform": "0", ...}}
const {chromium} = require('playwright'), fs = require('fs'), path = require('path');
(async () => {
  const [form, answers, out] = process.argv.slice(2), A = JSON.parse(fs.readFileSync(answers, 'utf8'));
  const b = await chromium.launch(), p = await (await b.newContext({viewport: {width: 1280, height: 900}, acceptDownloads: true})).newPage(), errors = [], hosts = [];
  p.on('pageerror', e => errors.push(String(e))); p.on('console', m => m.type() === 'error' && errors.push(m.text())); p.on('request', r => /^https?:/.test(r.url()) && hosts.push(r.url()));
  await p.goto('file://' + path.resolve(form));
  const t = Date.now();
  for (const [id, a] of Object.entries(A)) {
    const box = p.locator(`.r[data-id="${id}"]`);
    for (const [k, v] of Object.entries(a)) k === 'device' ? await box.locator('input[name=device]').fill(v) : await box.locator(`select[name=${k}]`).selectOption(v);
  }
  await p.reload();                                   // answers must survive closing the page
  const [d] = await Promise.all([p.waitForEvent('download'), p.click('#exp')]);
  await d.saveAs(out);
  console.log(JSON.stringify({position: await p.textContent('#pos'), records: await p.locator('.r').count(), seconds: (Date.now() - t) / 1000, errors, network: hosts.length}));
  await b.close(); process.exit(errors.length || hosts.length ? 1 : 0);
})();
