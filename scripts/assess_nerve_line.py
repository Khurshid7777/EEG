"""Blind check of the common line (docs/increment226_protocol.md).

    python scripts/assess_nerve_line.py form                 the blank form for the writer of the cases
    python scripts/assess_nerve_line.py count CASES.json     one count on the frozen rules"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_auto as auto  # noqa: E402
import nerve_ear as ear  # noqa: E402
import nerve_enmg as enmg  # noqa: E402
import nerve_line as line  # noqa: E402
import nerve_whole as whole  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

RUN = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),N=require(p+'enmg.js'),A=require(p+'ear.js'),V=require(p+'auto.js'),W=require(p+'whole.js'),L=require(p+'line.js'),d=JSON.parse(require('fs').readFileSync(0)),B={exam:d.E,enmg:d.N,ear:d.A,veg:d.V},F={rank:X.rank,urgent:X.urgent,enmgRead:N.enmgRead,earRead:A.earRead,autoRead:V.autoRead};
console.log(JSON.stringify(d.asks.map(s=>L.lineRead(d.L,B,s,W.wholeRead(d.W,B,s,F),s.limb,s.side,F))))"""


def state(c):
    return {"limb": c["limb"], "side": c["side"], "marks": c.get("marks") or {}, "enmg": {**(enmg.HEALTHY if c.get("enmg_done") else {}), **(c.get("enmg") or {})}, "eeg": c.get("eeg") or {}, "line": c.get("line") or {}}


def read(cases):
    data = {"W": whole.data(), "L": line.data(), "E": exam_data(), "N": enmg.data(), "A": ear.data(), "V": auto.data(), "asks": [state(c) for c in cases]}
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps(data))
    if p.returncode:
        raise SystemExit(p.stderr[-800:])
    return json.loads(p.stdout)


def count(cases):
    inside, sure_wrong, rows = 0, 0, []
    for c, r in zip(cases, read(cases)):
        meet = r["meet"]
        hit = bool(meet) and c["station"] in meet
        wrong = bool(meet) and len(meet) == 1 and not hit
        inside, sure_wrong = inside + hit, sure_wrong + wrong
        rows.append((c["id"], c["station"], meet, "верно" if hit else "НЕВЕРНО" if wrong else "мимо", {x["k"]: x["bad"] for x in r["rows"] if x["bad"]}))
    return inside, sure_wrong, rows


def narrow(rows):
    return sum(bool(x[2]) and len(x[2]) <= 2 for x in rows)


def form():
    E = exam_data()
    f = {"stations": line.STATIONS, "limb": {"hand": "рука", "leg": "нога"}, "side": "L или R: сторона больной руки или ноги",
         "marks": {"ключ": "проба|L или проба|R; признаки без стороны: признак|M. Значения: bad или ok; для рефлексов low, high или ok", "пробы": {k: f"{t['name']} ({t['kind']})" for k, t in E["tests"].items() if k != "eeg"}, "без стороны": {k: v["name"] for k, v in E["midline"].items()}},
         "enmg": {"ключ": "нерв.показатель|L или R; 0 означает «нет ответа»", "нервы и показатели": enmg.ROWS, "показатели": {k: v[:2] for k, v in enmg.MEASURES.items()}, "пределы нормы на бланке": enmg.NORMS["preston"]["lim"], "здоровый человек": enmg.HEALTHY,
                  "игла": {"ключ": "needle.мышца|L или R", "мышцы": enmg.MUSCLES, "значения": enmg.NEEDLE}, "частая стимуляция": {"ключ": "rns.место, без стороны (не rns.hand|L); падение ответа в процентах", "места": enmg.RNS}, "вызванные потенциалы": enmg.EP},
         "eeg": {k: v for k, v in whole.EEG.items()}, "line": {"ключ": "tms|hand или leg|L или R", "значения": line.TMS}}
    print(json.dumps(f, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "form":
        form()
    else:
        cs = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        a, b, rows = count(cs)
        for x in rows:
            print(*x)
        print(f"верный участок внутри названного: {a} из {len(cs)}; уверенно неверно: {b}; участок не шире двух: {narrow(rows)}")
