"""Blind count of the hearing panel (docs/increment218_protocol.md): python scripts/assess_ear_panel.py cases.json"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAME = {"nerve": {"nerve"}, "upper": {"upper"}, "both": {"both"}, "ear": {"ear", "unclear"}, "deaf": {"silent"}}


def read(cases):
    sys.path.insert(0, str(HERE))
    import nerve_ear

    js = "const N=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.v.map(v=>{const r=N.earRead(d.D,v);return {places:r.places.map(p=>[p.id,p.sure]),notes:r.notes,urgent:r.urgent,normal:r.normal}})))"
    return json.loads(subprocess.run(["node", "-e", js, str(HERE / "nerve_ear.js")], input=json.dumps({"D": nerve_ear.data(), "v": [c["v"] for c in cases]}), capture_output=True, text=True, check=True).stdout)


def count(cases, said):
    z = list(zip(cases, said))
    ill = [(c, r) for c, r in z if c["place"] in SAME]
    hit = lambda c, r: any(p.split("|")[0] in SAME[c["place"]] and c["side"] in ("both", p[-1]) for p, _ in r["places"][:1 if c["side"] != "both" else 2])  # noqa: E731
    return {"placed": len(ill), "right": [c["id"] for c, r in ill if hit(c, r)], "falsely_normal": [c["id"] for c, r in z if r["normal"] and (c["urgent"] or c["place"] in SAME)],
            "urgent": sum(c["urgent"] for c in cases), "missed": [c["id"] for c, r in z if c["urgent"] and not r["urgent"]], "extra": [c["id"] for c, r in z if not c["urgent"] and r["urgent"]]}


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    said = read(cases)
    r = count(cases, said)
    print(f"место верно {len(r['right'])} из {r['placed']}; ложное «в норме» {len(r['falsely_normal'])}; срочных поймано {r['urgent'] - len(r['missed'])} из {r['urgent']}; лишних {len(r['extra'])} из {len(cases) - r['urgent']}")
    for c, w in zip(cases, said):
        tags = [n for n, k in (("НОРМА!", "falsely_normal"), ("ПРОПУСК СРОЧНОГО", "missed"), ("ЛИШНЕЕ", "extra")) if c["id"] in r[k]] + (["место"] if c["place"] in SAME and c["id"] not in r["right"] else [])
        if tags:
            print("-", c["id"], "+".join(tags), "" if c["sure"] else "(спорная)", c["place"], c["side"], "|", c["story"][:200], "|", json.dumps(c["v"], ensure_ascii=False), "|", w["places"], "|", "; ".join(x[:80] for x in w["notes"]))
