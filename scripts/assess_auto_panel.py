"""Blind count of the panel of pulse and pressure (docs/increment215_protocol.md): python assess_auto_panel.py cases.json [folder with other rules]"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent).resolve()
SAME = {"nerves": {"release", "late", "vagal", "wide"}, "fluid": {"fluid", "drop"}, "race": {"race"}, "sweat": {"sweat"}}


def read(cases):
    sys.path.insert(0, str(HERE))
    import nerve_auto

    js = "const N=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.v.map(v=>N.autoRead(d.D,v))))"
    return json.loads(subprocess.run(["node", "-e", js, str(HERE / "nerve_auto.js")], input=json.dumps({"D": nerve_auto.data(), "v": [c["v"] for c in cases]}), capture_output=True, text=True, check=True).stdout)


def count(cases, said):
    z = list(zip(cases, said))
    u = [(c, r) for c, r in z if c["urgent"]]
    calm = [(c, r) for c, r in z if not c["urgent"]]
    place = [(c, r) for c, r in z if c["cause"] in SAME]
    return {"urgent": len(u), "missed": [c["id"] for c, r in u if not r["urgent"]], "routine": len(calm), "extra": [c["id"] for c, r in calm if r["urgent"]],
            "falsely_normal": [c["id"] for c, r in z if r["normal"] and (c["urgent"] or c["cause"] in SAME)], "placed": len(place), "other_place": [c["id"] for c, r in place if not SAME[c["cause"]] & {p["id"] for p in r["places"]}]}


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    said = read(cases)
    r = count(cases, said)
    print(f"срочных поймано {r['urgent'] - len(r['missed'])} из {r['urgent']}; лишних {len(r['extra'])} из {r['routine']}; ложное «в норме» {len(r['falsely_normal'])}; место совпало {r['placed'] - len(r['other_place'])} из {r['placed']}")
    for c, w in zip(cases, said):
        tags = [n for n, k in (("ПРОПУСК", "missed"), ("ЛИШНЕЕ", "extra"), ("ЛОЖНАЯ НОРМА", "falsely_normal"), ("ДРУГОЕ МЕСТО", "other_place")) if c["id"] in r[k]]
        if tags:
            print("-", "+".join(tags), c["id"], "" if c["sure"] else "(спорная метка)", c["cause"], "|", c["story"][:230], "|", json.dumps(c["v"], ensure_ascii=False), "|", [p["id"] for p in w["places"]], [x[:60] for x in w["urgent"]])
