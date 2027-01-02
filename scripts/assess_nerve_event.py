"""Blind check of the section on events (docs/increment240_protocol.md).

    python scripts/assess_nerve_event.py CASES.json [-v]"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_event as ev  # noqa: E402

RUN = "const E=require(process.argv[1]+'/nerve_event.js'),[D,l]=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(l.map(v=>E.eventRead(D,v))))"


def assess(cases):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], input=json.dumps([ev.data(), [{"age": c["age"], **c["answers"]} for c in cases]]), capture_output=True, text=True, check=True)
    rs = json.loads(p.stdout)
    named = [[x["id"] for x in r["list"]] for r in rs]
    grown = [i for i, c in enumerate(cases) if c["age"] >= 18]                  # a child gets no name, only what is urgent
    calm = [i for i, c in enumerate(cases) if not c["ambulance_now"]]
    n = len(grown)
    got = {"среди названных": sum(cases[i]["event"] in named[i] for i in grown), "первым": sum(named[i][:1] == [cases[i]["event"]] for i in grown), "в среднем названо": round(sum(len(named[i]) for i in grown) / n, 2),
           "пропущена скорая": sum(bool(c["ambulance_now"]) and not r["ambulance"] for c, r in zip(cases, rs)), "лишняя скорая": sum(bool(rs[i]["ambulance"]) for i in calm), "не нужна скорая": len(calm), "взрослых": n}
    ok = got["среди названных"] >= .9 * n and got["первым"] >= .7 * n and got["в среднем названо"] <= 3 and not got["пропущена скорая"] and got["лишняя скорая"] <= .5 * len(calm)
    return got, ok, named, rs


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    got, ok, named, rs = assess(cases)
    print(got, "ВЫПОЛНЕНО" if ok else "НЕ ВЫПОЛНЕНО")
    if "-v" in sys.argv:
        for c, l, r in zip(cases, named, rs):
            if l[:1] != [c["event"]] or bool(c["ambulance_now"]) != bool(r["ambulance"]):
                print(f"\n{c['id']} {c['event']} скорая {c['ambulance_now']} | названо {l} скорая {bool(r['ambulance'])}\n  {c['story']}\n  {json.dumps(c['answers'], ensure_ascii=False)}\n  {c['why']}")
