"""How often the nerve page raises an urgent warning, and how often for nothing (increment 212).

    python scripts/assess_urgent_alarms.py cases.json [older_nerve_exam.js]     invented cases, not patients"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JS = "const X=require(process.argv[1]);console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(m=>X.urgent(m))))"


def warnings(marks: list[dict], rules: Path = HERE / "nerve_exam.js") -> list[list[str]]:
    p = subprocess.run(["node", "-e", JS, str(Path(rules).resolve())], capture_output=True, text=True, input=json.dumps(marks), check=True)
    return json.loads(p.stdout)


def count(cases: list[dict], said: list[list[str]]) -> dict:
    hit = [c["id"] for c, w in zip(cases, said) if c["urgent"] and w]
    missed = [c["id"] for c, w in zip(cases, said) if c["urgent"] and not w]
    false = [c["id"] for c, w in zip(cases, said) if not c["urgent"] and w]
    return {"urgent": len(hit) + len(missed), "caught": len(hit), "missed": missed, "routine": sum(not c["urgent"] for c in cases), "false": false}


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for rules in [HERE / "nerve_exam.js", *map(Path, sys.argv[2:])]:
        said = warnings([c["marks"] for c in cases], rules)
        r = count(cases, said)
        print(f"{rules.name}: срочных поймано {r['caught']} из {r['urgent']}, ложных {len(r['false'])} из {r['routine']}")
        for c, w in zip(cases, said):
            if c["urgent"] != bool(w):
                print("  ПРОПУСК" if c["urgent"] else "  ЛИШНЕЕ", c["id"], c.get("disease", ""), "| спорная метка" if c.get("sure") is False else "", "|", c["story"][:170], "|", "; ".join(x[:80] for x in w))
