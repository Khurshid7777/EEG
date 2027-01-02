"""Teaching page "nerves and cortex": a drawn body, bones, 14 nerves, the spinal cord and the average cortex (increments 178, 179).

    python scripts/build_nerve_page.py OUT.html

One file, no network. The body and the nerves are drawn by hand from simple shapes: a scheme, not an anatomical atlas.
The page is not part of the case page and reads no recordings.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nerve_cord as cord  # noqa: E402
import nerve_vessels as ves  # noqa: E402
import nerve_enmg as enmg  # noqa: E402
import nerve_auto as veg  # noqa: E402
import nerve_ear as ear  # noqa: E402
import nerve_event as event  # noqa: E402
import nerve_event_kid as event_kid  # noqa: E402
import nerve_whole as whole  # noqa: E402
import nerve_line as line  # noqa: E402
import nerve_exam as exam  # noqa: E402
import nerve_skin as skin  # noqa: E402
import nerve_spot as spotm  # noqa: E402
from nerve_conditions import CONDITIONS  # noqa: E402
import nerve_syndromes as syn  # noqa: E402
from nerve_atlas import BRAINSTEM, CAUDA, CORD, COURSE, PLEXUS, SITES, TEXT, WAYS, root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/neurolens/outputs"
CASES = ROOT / "scripts/nerve_cases.json"            # teaching cases written without seeing the rules
BODY = ROOT / "scripts/nerve_body.json"               # made by make_nerve_body.py from BodyParts3D
REVIEW = ROOT / "scripts/nerve_review.json"          # answers of physicians, written by apply_nerve_review.py

BODY_LICENSE = """Тело: кожа, кости и мышцы
BodyParts3D, (c) The Database Center for Life Science, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Mitsuhashi N. et al. BodyParts3D: 3D structure database for anatomical concepts. Nucleic Acids Res. 2009;37:D782-D785.
Prepared for the web by Human Atlas (github.com/vinaysingh-05/human-atlas) and @dagno/anatomy-model 0.1.2 (npm), CC BY 4.0.
Изменено здесь: модель подогнана под суставы нашей схемы, половые органы убраны, свод черепа не показан, веки закрыты, поверхность сглажена и упрощена.

Мозг
"""


def _cone(p, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * t)


def _ball(p, c, r):
    r = np.array(r, float)
    q = (p - np.array(c, float)) / r
    n = np.linalg.norm(q, axis=-1)
    return n * (n - 1) / np.maximum(np.linalg.norm(q / r, axis=-1), 1e-6)


def _join(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


FINGERS = ((.027, .722, .0085), (.009, .708, .0088), (-.009, .714, .0085), (-.026, .735, .0076))      # index, middle, ring, little; palm forward
TOES = ((.092, .138, .0105), (.106, .137, .0072), (.117, .130, .0070), (.127, .120, .0068), (.136, .108, .0068))


def _head(q):
    d = _join(_ball(q, (0, 1.655, -.005), (.078, .098, .100)), _ball(q, (0, 1.585, .032), (.052, .062, .062)), .03)
    d = _join(d, _cone(q, (0, 1.640, .090), (0, 1.603, .108), .0065, .0115), .012)               # nose
    d = _join(d, _ball(q, (.010, 1.600, .098), (.008, .007, .009)), .008)
    d = -_join(-d, _ball(q, (.031, 1.643, .101), (.019, .012, .014)), .014)                      # eye sockets
    d = _join(d, _ball(q, (.031, 1.642, .078), (.0125, .0125, .0125)), .004)
    d = _join(d, _cone(q, (.012, 1.664, .092), (.045, 1.664, .076), .005, .004), .012)           # brow
    d = _join(d, _ball(q, (0, 1.574, .093), (.020, .0045, .009)), .005)                         # lips
    d = _join(d, _ball(q, (0, 1.565, .091), (.017, .0050, .009)), .005)
    d = _join(d, _ball(q, (0, 1.540, .078), (.020, .014, .015)), .016)                          # chin
    return _join(d, _ball(q, (.079, 1.628, -.006), (.008, .030, .018)), .008)


def _arm(q):
    d = _join(_cone(q, (.175, 1.375, -.01), (.262, 1.115, -.005), .052, .039), _cone(q, (.262, 1.115, -.005), (.335, .885, .035), .041, .025), .02)
    d = _join(d, _ball(q, (.283, 1.05, .008), (.043, .085, .043)), .02)
    d = _join(d, _ball(q, (.354, .828, .045), (.039, .048, .0165)), .016)
    d = _join(d, _ball(q, (.378, .838, .057), (.016, .028, .014)), .012)                         # ball of the thumb
    d = _join(d, _ball(q, (.330, .835, .052), (.012, .030, .012)), .010)
    for dx, y, r in FINGERS:
        k, t = np.array((.355 + dx, .795, .046)), np.array((.362 + dx * 1.35, y, .055))
        d = _join(d, _cone(q, k, t, r + .0018, r), .006)
        for u in (.42, .74):                                                                     # joints
            d = _join(d, _ball(q, k + u * (t - k), (r + .0016,) * 3), .004)
    return _join(d, _join(_cone(q, (.372, .85, .05), (.402, .812, .062), .0125, .0105), _cone(q, (.402, .812, .062), (.424, .78, .070), .0105, .0092), .004), .010)


def _leg(q):
    d = _join(_cone(q, (.088, .87, -.005), (.098, .50, .0), .086, .054), _cone(q, (.098, .50, .0), (.102, .10, -.022), .054, .034), .03)
    d = _join(d, _ball(q, (.102, .375, -.028), (.052, .115, .054)), .03)
    d = _join(d, _ball(q, (.099, .512, .040), (.026, .032, .018)), .02)                          # knee cap
    d = _join(d, _ball(q, (.104, .040, -.060), (.029, .034, .030)), .02)                         # heel
    d = _join(d, _cone(q, (.104, .062, -.020), (.114, .030, .085), .034, .022), .03)
    d = _join(d, _ball(q, (.112, .028, .080), (.042, .020, .034)), .02)
    for x in (.072, .136):
        d = _join(d, _ball(q, (x, .098 if x < .1 else .088, -.026), (.010, .013, .012)), .010)     # ankle bones
    for x, z, r in TOES:
        d = _join(d, _cone(q, (x * .72 + .032, .022, .088), (x, .015, z), r + .001, r), .006)
    return d


def _trunk(q):
    trunk = [(_ball(q, (0, 1.24, 0), (.165, .20, .105)), .05), (_ball(q, (0, 1.06, .005), (.135, .17, .092)), .06), (_ball(q, (0, .93, -.005), (.165, .115, .112)), .05),
             (_cone(q, (0, 1.385, -.012), (.155, 1.385, -.01), .058, .05), .05), (_cone(q, (0, 1.40, -.015), (0, 1.53, .0), .056, .052), .035), (_ball(q, (.062, .905, -.055), (.075, .075, .065)), .03)]
    d = trunk[0][0]
    for x, k in trunk[1:]:
        d = _join(d, x, k)
    return d


def _half(p):
    q = p.copy()
    q[..., 0] = np.abs(q[..., 0])
    return q


def body(p):
    """Signed distance to the figure; metres, x to the patient's left, y up, z forward."""
    q = _half(p)
    return _join(_join(_join(_trunk(q), _head(q), .025), _arm(q), .03), _leg(q), .025)


def figure():
    """The skin of the figure: points, normals, triangles. A real body since increment 245; ``body`` above only divides it into parts."""
    d = json.loads(BODY.read_text(encoding="utf-8"))["body"]
    v, n, f = (np.frombuffer(base64.b64decode(d[k]), t).reshape(-1, 3) for k, t in (("p", "<i2"), ("n", "i1"), ("f", "<u2")))
    return v / 1e4, n / 127, f.astype(int)


def b64(a, t):
    return base64.b64encode(np.asarray(a).astype(t).tobytes()).decode()


def data() -> dict:
    real = json.loads(BODY.read_text(encoding="utf-8"))
    v, n, _ = figure()
    m = json.loads((OUT / "brain_mesh.json").read_text(encoding="utf-8"))
    p = np.frombuffer(base64.b64decode(m["p"]), "<i2").reshape(-1, 3) / 2e4
    cen = np.frombuffer(base64.b64decode(m["c"]), "u1")
    mid, half = (p.max(0) + p.min(0)) / 2, (p.max(0) - p.min(0)) / 2
    s = min(.068 / half[0], .078 / half[1], .088 / half[2])
    place = {"scale": s, "at": [0, 1.668, -.006], "mid": mid.tolist()}
    def spot(center: str, side: int, quantile: float | None):
        """A point of the cortex strip: by height for the hand and the face, nearest to the midline for the leg."""
        q = p[(cen == m["centers"].index(center) + 1) & (p[:, 0] * side > 0)]
        w = q[np.argmin(np.abs(q[:, 1] - np.quantile(q[:, 1], quantile)))] if quantile is not None else q[np.argmin(np.abs(q[:, 0]) - .3 * q[:, 1])]
        return ((w - mid) * s + place["at"]).tolist()

    spots = {f"{c}_{part}_{name}": spot(c, side, qu) for c in ("sensation", "movement") for part, qu in (("hand", .72), ("leg", None), ("face", .3)) for name, side in (("left", 1), ("right", -1))}
    inner = lambda q: [q[0] * .55, (1.64 + q[1]) / 2, q[2] * .5]  # noqa: E731
    neck, loin = [[0, 1.45, -.034], *BRAINSTEM], [[.004, 1.09, -.056], [.003, 1.22, -.052], [.003, 1.34, -.045], [.003, 1.45, -.034], *BRAINSTEM]
    over = [[-.008, 1.60, -.01], [-.015, 1.635, -.008]]                    # crosses to the other side in the brainstem
    h, f = spots["sensation_hand_right"], spots["sensation_leg_right"]
    mh, mf = spots["movement_hand_right"], spots["movement_leg_right"]
    auto = {"up_hand": [root("C6"), *neck, *over, inner(h), h], "up_foot": [*loin, *over, inner(f), f],
            "down_hand": [mh, inner(mh), *over[::-1], *neck[::-1], root("C8")], "down_foot": [mf, inner(mf), *over[::-1], *loin[::-1], root("L5")]}
    ways = {}
    for k, (name, pieces, stations, times, start, said) in WAYS.items():
        pieces = [auto[x] if isinstance(x, str) else x for x in pieces]
        ways[k] = {"name": name, "pieces": pieces, "stations": stations, "times": times, "start": [start[0], start[1] or pieces[0][0]], "said": said}
    keys = ("name", "roots", "moves", "feels", "test", "lost", "twin", "eeg")
    nerves = {k: {**dict(zip(keys, TEXT[k])), "lines": c[0], "skin": c[1], "part": c[2], "sites": SITES.get(k, [])} for k, c in COURSE.items()}
    areas = skin.areas(v, n)
    return {"skin": {"nerve": b64(areas["nerve"], "u1"), "root": b64(areas["root"], "u1"), "names": skin.NERVE_AREAS, "roots": skin.ROOT_AREAS, "points": skin.POINTS}, "body": real["body"], "bones": real["bones"], "flesh": real["flesh"], "brain": {**{k: m[k] for k in "pfsc"}, "electrodes": m["electrodes"], "sens": m["centers"].index("sensation") + 1, "mot": m["centers"].index("movement") + 1, **place},
            "nerves": nerves, "spot": spotm.data(), "cord_line": CORD, "plexus": PLEXUS, "cord": cord.data(), "event": event.data(), "event_kid": event_kid.data(), "whole": whole.data(), "line": line.data(), "joint": json.loads((ROOT / "scripts/nerve_joint.json").read_text(encoding="utf-8")), "auto": {**veg.data(), "stand": json.loads((ROOT / "scripts/nerve_stand_samples.json").read_text())}, "ear": {**ear.data(), "real": json.loads((ROOT / "scripts/nerve_ear_samples.json").read_text())}, "enmg": {**enmg.data(), "samples": json.loads((ROOT / "scripts/nerve_enmg_samples.json").read_text())}, "vessels": {**ves.data(), "t": ves.b64(ves.territories(ves.mesh()))}, "cauda": CAUDA, "spots": spots, "ways": ways, "exam": exam_data(), "review": review_items(), "ills": [dict(zip(("name", "places", "onset", "typical", "proof", "eeg", "urgent"), c)) for c in CONDITIONS] + syn.data(), "cases": json.loads(CASES.read_text(encoding="utf-8")) if CASES.exists() else []}


def exam_data() -> dict:
    keys = ("kind", "part", "name", "how", "nerves", "roots", "spot")
    on = {n for t in exam.TESTS.values() for n in t[4]}
    return {"tests": {k: dict(zip(keys, t)) for k, t in exam.TESTS.items()}, "midline": {k: {"name": n, "how": h} for k, (n, h) in exam.MIDLINE.items()}, "roots": exam.ROOT_NAMES,
            "nerves": {k: TEXT[k][0] for k in COURSE if k in on}, "core": exam.CORE, "complaints": exam.COMPLAINTS, "muscles": exam.MUSCLES}


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def review_items() -> dict:
    """Every text a physician checks, with its fingerprint: a text changed later loses the mark "checked"."""
    said = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}
    items = {}
    for k in COURSE:
        t = TEXT[k]
        items["card:" + k] = [t[0], f"Корешки: {t[1]}. Двигает: {t[2]}. Чувствует: {t[3]}. Проба: {t[4]} Если повреждён: {t[5]}. Нерв или мозг: {t[6]}"]
    for k, (_, _, name, how, nerves, roots, _) in exam.TESTS.items():
        uses = ", ".join([TEXT[n][0] for n in nerves] + roots)
        items["test:" + k] = [name, how + (f" Зависит от: {uses}." if uses else "")]
    for c in CONDITIONS:
        items["ill:" + c[0]] = [c[0], f"Начало: {c[2]}. {c[3]} Подтверждают: {c[4]}. ЭЭГ: {c[5]}" + (" Срочно." if c[6] else "")]
    for s in syn.SYNDROMES:
        items["ill:" + s["name"]] = [s["name"], f"Начало: {s['onset']}. {s['typical']} {s['alert']} Подтверждают: {s['proof']}. ЭЭГ: {s['eeg']} ЭНМГ: {s['enmg']} Путают: {s['twin']}" + (" Срочно." if s["urgent"] else "")]
    for k, p in cord.PRESETS.items():
        items["cord:" + k] = ["Спинной мозг: " + p["name"], f"{p['clue']} Отчего бывает: {p['why']}" + (" Срочно." if p["urgent"] else "")]
    for k, (name, why) in enmg.TEXT.items():
        items["enmg:" + k] = ["ЭНМГ: " + name, why]
    for k, p in whole.people().items():
        items["whole:" + k] = ["Всё вместе: " + p["name"], "Первым названо: " + (p["main"] or "отклонений нет")]
    for k, x in line.STUDIES.items():
        items["line:" + k] = ["Один путь: " + x["name"], f"{x['what']} Видит: {', '.join(line.NAMES[q].lower() for q in x['sees'])}."]
    for k, x in {**{"pair:" + k: t for k, t in line.PAIRS.items()}, **{"time:" + k: t["text"] for k, t in line.TIME.items()}}.items():
        items["line:" + k] = ["Один путь: " + ("что видно вместе" if k.startswith("pair") else "сроки"), x]
    for k, (name, why) in veg.TEXT.items():
        items["auto:" + k] = ["Пульс и давление: " + name, why]
    for i, c in enumerate(veg.CRITERIA, 1):
        items[f"auto:rule:{i}"] = [f"Пульс и давление, правило {i}", f"{c['rule']} ({c['source']})"]
    for k, (name, why) in ear.TEXT.items():
        items["ear:" + k] = ["Слух: " + name, why]
    for i, c in enumerate(ear.CRITERIA, 1):
        items[f"ear:rule:{i}"] = [f"Слух, правило {i}", f"{c['rule']} ({c['source']})"]
    for i, c in enumerate(enmg.CRITERIA, 1):
        items[f"enmg:rule:{i}"] = [f"ЭНМГ, правило {i}", f"{c['rule']} ({c['source']})"]
    for k, x in enmg.NORMS.items():
        items["enmg:norm:" + k] = ["ЭНМГ, нормы: " + x["name"], "; ".join(f"{enmg.NERVES[a.split('.')[0]]}: {enmg.MEASURES[a.split('.')[1]][0].lower()} {v}" for a, v in x["lim"].items())]
    for k, a in ves.ARTERIES.items():
        items["ves:" + k] = ["Сосуды мозга: " + a["name"], f"{a['clue']} ЭЭГ: {a['eeg']}"]
    for k, p in spotm.PLACES.items():
        items["spot:" + k] = [f"Место на нерве: {p['name']}, {p['where']}", f"{p['feels']} Остаётся: {p['stays']}" + (f" Срочно: {p['red']}" if p["red"] else "")]
    for k, x in spotm.KINDS.items():
        items["spot:kind:" + k] = ["Что в нерве: " + x[0], f"{x[1]} ЭНМГ: {x[2]} {x[3]['both']}"]
    out = {}
    for k, (name, text) in items.items():
        h, was = fingerprint(name + text), said.get(k, {})
        same = was.get("h") == h
        out[k] = {"name": name, "text": text, "h": h, "ok": same and was.get("state") == "ok", "fix": was.get("text", "") if same and was.get("state") == "fix" else ""}
    return out


def main(out: Path) -> None:
    html = (ROOT / "scripts/nerve_page.html").read_text(encoding="utf-8")
    lic = BODY_LICENSE + (OUT / "BRAIN_LICENSES.txt").read_text(encoding="utf-8")
    rules = (ROOT / "scripts/nerve_exam.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_exam_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_skin.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_skin_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_fit.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_fit_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_cord.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_cord_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_vessels.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_vessels_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_enmg.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_enmg_waves.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_enmg_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_ear.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_ear_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_auto.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_auto_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_event.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_event_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_whole.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_whole_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_line.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_line_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_syn.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_syn_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_joint_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_spot.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_spot_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_sum.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_sum_ui.js").read_text(encoding="utf-8")
    fill = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")  # noqa: E731
    out.write_text(html.replace("/*EXAM*/", rules).replace("/*DATA*/null", fill(data())).replace("/*LICENSES*/null", fill(lic)), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
