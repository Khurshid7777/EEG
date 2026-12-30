"""Rules of "where to look" on teaching cases: python scripts/assess_nerve_cases.py CASES.json"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_nerve_page import exam_data  # noqa: E402

RUN = """const X=require(process.argv[1]),fs=require('fs'),E=JSON.parse(fs.readFileSync(process.argv[2])),C=JSON.parse(fs.readFileSync(process.argv[3]));
console.log(JSON.stringify(C.map(c=>({top:X.rank(E,c.marks).map(h=>[h.id,h.left,h.against]),urgent:X.urgent(c.marks)}))))"""


def assess(cases):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "e").write_text(json.dumps(exam_data()), encoding="utf-8")
        (Path(d) / "c").write_text(json.dumps(cases), encoding="utf-8")
        got = json.loads(subprocess.run(["node", "-e", RUN, str(HERE / "nerve_exam.js"), d + "/e", d + "/c"], capture_output=True, text=True, check=True).stdout)
    out = []
    for c, g in zip(cases, got):
        good, ids = {c["place"], *c["also"]}, [t[0] for t in g["top"]]
        out.append({"id": c["id"], "place": c["place"], "first": bool(ids) and ids[0] in good, "three": bool(good & set(ids[:3])), "rank": next((i + 1 for i, x in enumerate(ids) if x in good), None), "got": g["top"][:3],
                    "urgent": c["urgent"], "warned": bool(g["urgent"])})
    return out


if __name__ == "__main__":
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    r = assess(cases)
    n, u = len(r), [x for x in r if x["urgent"]]
    print(f"случаев {n}; первым {sum(x['first'] for x in r)}; в первых трёх {sum(x['three'] for x in r)}; срочных {len(u)}, помечено {sum(x['warned'] for x in u)}; лишних срочных {sum(x['warned'] for x in r if not x['urgent'])}")
    for x, c in zip(r, cases):
        if not x["first"] or (x["urgent"] != x["warned"]):
            print(x["id"], c["disease"], "|", x["place"], "ранг", x["rank"], "| срочно" if x["urgent"] else "|", "предупр." if x["warned"] else "нет предупр.", x["got"][:2])
            print("    ", {k: v for k, v in c["marks"].items()})
