"""Blind count of the ENMG panel (docs/increment216_protocol.md): python scripts/assess_enmg_panel.py cases.json"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAME = {"median": {"median"}, "ulnar": {"ulnar"}, "fibular": {"fibular"}, "other_nerve": {"fibre", "nerve"}, "root": {"root", "proximal", "roots"}, "plexus": {"plexus", "plexleg"}, "axon": {"poly", "multi", "acute"}, "sheath": {"sheath", "sparing", "acute"}, "neuron": {"neuron", "motor"},
        "muscle": {"muscle", "myotonia"}, "junction": {"junction", "release"}, "central": {"optic", "cord", "brainway", "longway", "pons"}, "face": {"blink_in", "blink_out"}}


def read(cases):
    sys.path.insert(0, str(HERE))
    import nerve_enmg
    from build_nerve_page import exam_data

    js = "const N=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.v.map(v=>{const r=N.enmgRead(d.D,d.E,v,'preston');return {places:r.places.map(p=>({id:p.id,text:p.text,sure:p.sure})),notes:r.notes,urgent:r.urgent}})))"
    return json.loads(subprocess.run(["node", "-e", js, str(HERE / "nerve_enmg.js")], input=json.dumps({"D": nerve_enmg.data(), "E": exam_data(), "v": [c["v"] for c in cases]}), capture_output=True, text=True, check=True).stdout)


def hit(c, p):
    side = p["id"].rsplit("|", 1)[1] if "|" in p["id"] else ""
    return p["text"] in SAME[c["cause"]] and (c["side"] == "both" or not side or side == c["side"])


def count(cases, said):
    z = list(zip(cases, said))
    ill = [(c, r) for c, r in z if c["cause"] in SAME]
    return {"falsely_normal": [c["id"] for c, r in ill if not r["places"] and any(x.startswith("Измеренное в норме") for x in r["notes"])], "placed": len(ill), "right": [c["id"] for c, r in ill if r["places"] and hit(c, r["places"][0])],
            "silent": [c["id"] for c, r in ill if not r["places"]], "surely_wrong": [c["id"] for c, r in z if r["places"] and r["places"][0]["sure"] and not (c["cause"] in SAME and hit(c, r["places"][0]))],
            "urgent": sum(c["urgent"] for c in cases), "missed": [c["id"] for c, r in z if c["urgent"] and not r["urgent"]], "extra": [c["id"] for c, r in z if not c["urgent"] and r["urgent"]]}


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    said = read(cases)
    r = count(cases, said)
    print(f"место верно {len(r['right'])} из {r['placed']}; молчит {len(r['silent'])}; уверенно неверно {len(r['surely_wrong'])}; ложное «в норме» {len(r['falsely_normal'])}; срочных поймано {r['urgent'] - len(r['missed'])} из {r['urgent']}; лишних {len(r['extra'])} из {len(cases) - r['urgent']}", flush=True)
    for c, w in zip(cases, said):
        tags = [n for n, k in (("НОРМА!", "falsely_normal"), ("УВЕРЕННО НЕВЕРНО", "surely_wrong"), ("ПРОПУСК СРОЧНОГО", "missed"), ("ЛИШНЕЕ СРОЧНОЕ", "extra"), ("молчит", "silent")) if c["id"] in r[k]]
        if c["cause"] in SAME and c["id"] not in r["right"] and not tags:
            tags = ["другое место"]
        if tags:
            print("-", c["id"], "+".join(tags), "" if c["sure"] else "(спорная)", f"{c['cause']} {c['side']} {c.get('also') or ''}", "|", c["disease"], "|", [p["id"] + ("" if p["sure"] else "?") for p in w["places"]], "|", "; ".join(x[:110] for x in w["notes"]))
