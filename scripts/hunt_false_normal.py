"""Spoil one value at a time and see whether any section still says «в норме» (increment 218, docs/increment218_protocol.md).

    python scripts/hunt_false_normal.py            prints every false calm found"""
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nerve_auto as auto  # noqa: E402
import nerve_ear as ear  # noqa: E402
import nerve_enmg as enmg  # noqa: E402
import nerve_whole as whole  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

HERE = Path(__file__).resolve().parent
JS = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),N=require(p+'enmg.js'),A=require(p+'ear.js'),V=require(p+'auto.js'),W=require(p+'whole.js'),S=require(p+'sum.js'),d=JSON.parse(require('fs').readFileSync(0));
const F={rank:X.rank,urgent:X.urgent,quiet:X.quiet,enmgRead:N.enmgRead,earRead:A.earRead,autoRead:V.autoRead,wholeRead:W.wholeRead},B={exam:d.E,enmg:d.N,ear:d.A,veg:d.V};
console.log(JSON.stringify(d.asks.map(a=>{const k=Object.keys(a)[0],r=k==='enmg'?N.enmgRead(d.N,d.E,a.enmg,'preston'):k==='ear'?A.earRead(d.A,a.ear):k==='veg'?V.autoRead(d.V,a.veg):null,s=S.sumRead(d.D,B,a,F);
 return {says:!!r&&(!!r.normal||r.notes.some(x=>/^Измеренное в норме/.test(x))),calm:s.calm,state:s.tests.filter(t=>t.key!=='exam'||k==='marks').map(t=>t.state)}})))"""


def read(asks):
    out = []
    data = {"D": whole.data(), "E": exam_data(), "N": enmg.data(), "A": ear.data(), "V": auto.data()}
    for i in range(0, len(asks), 4000):
        p = subprocess.run(["node", "-e", JS, str(HERE)], input=json.dumps({**data, "asks": asks[i:i + 4000]}), capture_output=True, text=True, check=True)
        out += json.loads(p.stdout)
    return out


def enmg_spoils():
    lim = enmg.NORMS["preston"]["lim"]
    for k, l in lim.items():
        low = enmg.MEASURES[k.split(".")[1]][2] == "low"
        for s in "LR":
            for name, f in (("чуть за пределом", .97 if low else 1.03), ("вдвое хуже", .5 if low else 2)):
                yield f"{k}|{s} {name}", {f"{k}|{s}": round(l * f, 3)}
            if k.split(".")[1] in ("amp", "samp", "f"):
                yield f"{k}|{s} нет ответа", {f"{k}|{s}": 0}
    for s in "LR":
        for n in ("ulnar", "fibular"):
            yield f"{n}.cve|{s} медленнее на 15", {f"{n}.cve|{s}": enmg.HEALTHY[f"{n}.cv|{s}"] - 15}
            yield f"{n}.ampe|{s} втрое меньше", {f"{n}.ampe|{s}": enmg.HEALTHY[f"{n}.ampp|{s}"] / 3}
        for n in ("median", "ulnar", "fibular", "tibial"):
            yield f"{n}.ampp|{s} втрое меньше", {f"{n}.ampp|{s}": enmg.HEALTHY[f"{n}.amp|{s}"] / 3}
            yield f"{n}.durp|{s} вдвое больше", {f"{n}.dur|{s}": 5, f"{n}.durp|{s}": 11}
        for m in enmg.MUSCLES:
            for v, t in enmg.NEEDLE[2:]:
                yield f"игла {m}|{s} {t}", {f"needle.{m}|{s}": v}
        for k, (_, vals) in enmg.EP.items():
            for v, t in vals[2:]:
                yield f"{k}|{s} {t}", {f"{k}|{s}": v}
        for k, (_, l) in enmg.BLINK.items():
            for v in (l + 2, 0):
                yield f"blink.{k}|{s}={v}", {f"blink.{k}|{s}": v}
        for v in (0, 40):
            yield f"h|{s}={v}", {f"h|{s}": v}
    for k in enmg.RNS:
        yield f"rns.{k}=12", {f"rns.{k}": 12}
    yield "effort=150", {"effort": 150}


def drop(v, f):
    return {k: x for k, x in v.items() if not f(k)}


ENMG_IF = {"всё указано": lambda v, k: v, "температура не указана": lambda v, k: drop(v, lambda a: a.startswith("temp")), "холод": lambda v, k: {**v, "temp_hand": 27, "temp_foot": 25}, "расстояния не подтверждены": lambda v, k: drop(v, lambda a: a == "dist"),
           "возраст не указан": lambda v, k: drop(v, lambda a: a == "age"), "16 лет": lambda v, k: {**v, "age": 16}, "80 лет": lambda v, k: {**v, "age": 80},
           "другая сторона не измерена": lambda v, k: v if "|" not in k else drop(v, lambda a: "|" in a and a[-1] != k.split("|")[1][0]), "другие числа этого нерва не измерены": lambda v, k: v if k.split(".")[0] not in enmg.NERVES else drop(v, lambda a: a.split(".")[0] == k.split(".")[0] and a[-1] == k.split("|")[1][0] and a != k.split(" ")[0])}


def ear_spoils():
    for s in "LR":
        for k, l in (("i", 2.06), ("iii", 4.22), ("v", 6.24)):
            for name, v in (("чуть позднее", round(l * 1.03, 2)), ("позднее на 30%", round(l * 1.3, 2)), ("пика нет", 0)):
                yield f"{k}|{s} {name}", {f"{k}|{s}": v}
        yield f"av|{s} слабее втрое", {f"av|{s}": .1}
        yield f"все пики поздние|{s}", {f"{k}|{s}": v for k, v in (("i", 2.6), ("iii", 4.8), ("v", 6.7))}
        yield f"ничего|{s}", {f"{k}|{s}": 0 for k in ("i", "iii", "v")}
    yield "sudden", {"sudden": "yes"}
    yield "ill", {"ill": "yes"}


EAR_IF = {"всё указано": lambda v, k: v, "громкость не подтверждена": lambda v, k: drop(v, lambda a: a == "loud"), "охлаждён": lambda v, k: {**v, "cool": "yes"}, "о состоянии не спросили": lambda v, k: drop(v, lambda a: a == "ill"), "возраст не указан": lambda v, k: drop(v, lambda a: a == "age"), "16 лет": lambda v, k: {**v, "age": 16}, "80 лет": lambda v, k: {**v, "age": 80},
          "женщина": lambda v, k: {**v, "sex": "F"}, "пол не указан": lambda v, k: drop(v, lambda a: a == "sex"), "другое ухо не измерено": lambda v, k: drop(v, lambda a: "|" in a and "|" in k and a[-1] != k.split("|")[1][0]), "третий пик не внесён": lambda v, k: v if k.startswith(("iii", "все", "ничего")) else drop(v, lambda a: a.startswith("iii|"))}


def auto_spoils():
    yield from (("s3 упало на 21", {"s3": 99}), ("d3 упало на 11", {"d3": 65}), ("s1 упало на 21", {"s1": 99}), ("s10 упало", {"s10": 95, "d10": 70, "h10": 80}), ("s0 85", {"s0": 85, "d0": 50}), ("s0 190", {"s0": 190}), ("d0 125", {"s0": 170, "d0": 125}), ("s3 75", {"s3": 75, "d3": 50}),
                ("h0 35", {"h0": 35}), ("h0 140", {"h0": 140}), ("h3 +35", {"h3": 101}), ("h1,h3 +35", {"h1": 101, "h3": 101}), ("ei 1,0", {"ei": 1.0}), ("vr 1,0", {"vr": 1.0}), ("r30 0,98", {"r30": .98}), ("faint stand", {"faint": "stand"}), ("faint bad", {"faint": "bad"}), ("ill", {"ill": "yes"}), ("bleed", {"bleed": "yes"}), ("dry", {"dry": "yes"}))
    for k in ("foot|L", "foot|R", "hand|L", "hand|R"):
        yield f"{k} 30", {k: 30}


AUTO_IF = {"всё указано": lambda v, k: v, "возраст не указан": lambda v, k: drop(v, lambda a: a == "age"), "16 лет": lambda v, k: {**v, "age": 16}, "80 лет": lambda v, k: {**v, "age": 80}, "ритм неправильный": lambda v, k: {**v, "rhythm": "no"}, "ритм не указан": lambda v, k: drop(v, lambda a: a == "rhythm"), "таблетки": lambda v, k: {**v, "pills": "yes"},
           "таблетки не указаны": lambda v, k: drop(v, lambda a: a == "pills"), "лёжа высокое": lambda v, k: {**v, "s0": v["s0"] + 30} if k.startswith(("s3", "s1", "d3")) else v, "1-я минута не измерена": lambda v, k: v if k.startswith(("s1", "h1")) else drop(v, lambda a: a in ("s1", "d1", "h1"))}


def exam_spoils():
    E = exam_data()
    for k, t in E["tests"].items():
        for s in "LR":
            for v in (("low", "high") if t["kind"] == "reflex" else ("bad",)):
                yield f"{k}|{s}={v}", {f"{k}|{s}": v}
    for k in E["midline"]:
        if k != "old":
            yield f"{k}|M", {f"{k}|M": "bad"}


def asks():
    """(section, condition, what is spoiled, the input)"""
    for name, base, spoils, ifs in (("enmg", enmg.HEALTHY, enmg_spoils, ENMG_IF), ("ear", ear.HEALTHY, ear_spoils, EAR_IF), ("veg", auto.HEALTHY, auto_spoils, AUTO_IF)):
        for what, change in spoils():
            for a, f in ifs.items():
                yield name, a, what, {name: {**f(dict(base), what), **change}}
            for (a, f), (b, g) in combinations(list(ifs.items())[1:], 2):
                yield name, f"{a} + {b}", what, {name: {**g(f(dict(base), what), what), **change}}
    E = exam_data()
    ok = {f"{k}|{s}": "ok" for k in E["tests"] for s in "LR"} | {f"{k}|M": "ok" for k in E["midline"] if k != "old"}
    for what, change in exam_spoils():
        yield "marks", "всё указано", what, {"marks": {**ok, **change}}
        yield "marks", "давно", what, {"marks": {**ok, **change, "old|M": "bad"}}


def hunt():
    a = list(asks())
    r = read([x[3] for x in a])
    return len(a), [(s, c, w, "раздел" if q["says"] else "итог") for (s, c, w, _), q in zip(a, r) if q["says"] or q["calm"]]


if __name__ == "__main__":
    healthy = read([{"enmg": enmg.HEALTHY}, {"ear": ear.HEALTHY}, {"veg": auto.HEALTHY}])
    print("здоровые:", [(x["says"], x["calm"]) for x in healthy])
    n, bad = hunt()
    print("проверено", n, "ложных", len(bad))
    seen = {}
    for s, c, w, where in bad:
        seen.setdefault((s, w, where), []).append(c)
    for (s, w, where), c in seen.items():
        print(f"- {s} | {w} | {where} | {', '.join(c)}")
