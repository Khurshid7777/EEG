"""Read what the page shows, not what the rules return, and look for false calm (docs/increment234_protocol.md).

    python scripts/hunt_false_calm_page.py docs/nerve_path.html            needs a browser (playwright for node); prints every false calm"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hunt_false_normal as h

JS = r"""const {chromium}=require('playwright');(async()=>{const d=JSON.parse(require('fs').readFileSync(0)),b=await chromium.launch(),g=await b.newPage({viewport:{width:1000,height:800}});g.on('pageerror',e=>{console.error(String(e));process.exit(3)});await g.goto('file://'+process.argv[1]);await g.waitForTimeout(500);
const out=await g.evaluate(asks=>{const CALM=/отклонений не найдено|место поражения не найдено|отклонений нет|нарушений пока нет|противоречия нет|измеренное в норме/i,GOOD=/не учт|отклонения есть|есть отклонения|вывода (пока )?нет|хуже нормы|это не значит, что всё в норме: (часть|данных)|срочн/i,res=[],put=s=>{ev={...(s.enmg||{})};av={...(s.ear||{})};vv={...(s.veg||{})};marks={...(s.marks||{})};we={};wl={};wex='';lpick=null;lfor='';eread()};
 const text=(t,ids)=>{tab=t;ui();return ids.map(i=>{const e=document.getElementById(i);return e?e.innerText:''}).join('\n')};
 for(const [i,s] of asks){put(s);const own={enmg:['enmg',['en_out']],ear:['ear',['ear_out']],veg:['veg',['veg_out']],marks:['exam',['answer','live']]}[Object.keys(s)[0]],seen={};
  for(const [n,t,ids] of [['раздел',own[0],own[1]],['итог','sum',['sum_out']],['всё вместе','whole',['wh_out']]]){seen[n]=text(t,ids);if(n==='всё вместе')seen['один путь']=document.querySelector('#ln_out .key')?.innerText||''}
  for(const [n,x] of Object.entries(seen)){const m=CALM.exec(x);if(m&&!GOOD.test(x))res.push([i,n,x.slice(Math.max(0,m.index-90),m.index+130).replace(/\s+/g,' ')])}}
 return res},d);console.log(JSON.stringify(out));await b.close()})()"""


def asks():
    """(section, condition, what is spoiled, the input); alone: nothing else is entered."""
    parts = (("enmg", h.enmg.HEALTHY, h.enmg_spoils, h.ENMG_IF), ("ear", h.ear.HEALTHY, h.ear_spoils, h.EAR_IF), ("veg", h.auto.HEALTHY, h.auto_spoils, h.AUTO_IF))
    for name, base, spoils, ifs in parts:
        for what, change in spoils():
            yield name, "больше ничего", what, {name: dict(change)}
            for a, f in ifs.items():
                yield name, a, what, {name: {**f(dict(base), what), **change}}
    for what, change in h.exam_spoils():
        yield "marks", "больше ничего", what, {"marks": dict(change)}


def read(page, a):
    # small portions and two browsers: a page that lives long eats the memory
    def part(k):
        p = subprocess.run(["node", "-e", JS, str(Path(page).resolve())], input=json.dumps([[i, a[i][3]] for i in range(k, min(k + 400, len(a)))]), capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(p.stderr[-800:])
        return json.loads(p.stdout)

    with ThreadPoolExecutor(2) as ex:
        return sorted(x for r in ex.map(part, range(0, len(a), 400)) for x in r)


if __name__ == "__main__":
    a = list(asks())
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    a = a[::step]
    bad = read(sys.argv[1], a)
    print("состояний", len(a), "ложных", len(bad))
    seen = {}
    for i, where, text in bad:
        seen.setdefault((a[i][0], where, text[60:150]), []).append(f"{a[i][2]} ({a[i][1]})")
    for (s, where, text), l in sorted(seen.items(), key=lambda x: -len(x[1]))[:40]:
        print(f"- {s} | {where} | {len(l)} | …{text}… | {'; '.join(l[:3])}")
