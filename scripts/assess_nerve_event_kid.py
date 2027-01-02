"""Blind check of what cannot wait in children (docs/increment242_protocol.md).

    python scripts/assess_nerve_event_kid.py CASES.json [-v]"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "const E=require(process.argv[1]+'/nerve_event.js');console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(v=>E.kidRead(v))))"


def assess(cases):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], input=json.dumps([c["answers"] for c in cases]), capture_output=True, text=True, check=True)
    rs = json.loads(p.stdout)
    got = {"пропущено": sum(c["urgent"] and not r["red"] for c, r in zip(cases, rs)), "нужна": sum(c["urgent"] for c in cases), "лишних": sum(not c["urgent"] and bool(r["red"]) for c, r in zip(cases, rs)), "не нужна": sum(not c["urgent"] for c in cases)}
    return got, got["пропущено"] == 0 and got["лишних"] <= .5 * got["не нужна"], rs


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    got, ok, rs = assess(cases)
    print(got, "ВЫПОЛНЕНО" if ok else "НЕ ВЫПОЛНЕНО")
    if "-v" in sys.argv:
        for c, r in zip(cases, rs):
            if bool(c["urgent"]) != bool(r["red"]):
                print(f"\n{c['id']} {c['event']} срочно {c['urgent']}\n  {c['story']}\n  {json.dumps(c['answers'], ensure_ascii=False)}\n  {c['why']}\n  страница: {r['red'] or r['soon']}")
