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
from nerve_conditions import CONDITIONS  # noqa: E402
import nerve_syndromes as syn  # noqa: E402
from nerve_atlas import BRAINSTEM, CAUDA, CORD, COURSE, PLEXUS, SITES, TEXT, WAYS, root  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/neurolens/outputs"
STEP = 0.0078
CASES = ROOT / "scripts/nerve_cases.json"            # teaching cases written without seeing the rules
REVIEW = ROOT / "scripts/nerve_review.json"          # answers of physicians, written by apply_nerve_review.py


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


def _settle(f, v):
    """Points moved onto the true surface, with their normals."""
    e = 5e-4
    for _ in range(3):
        g = np.stack([f(v + e * np.eye(3)[k]) - f(v - e * np.eye(3)[k]) for k in range(3)], -1) / (2 * e)
        v = v - np.clip(f(v) / np.maximum((g ** 2).sum(1), .2), -.003, .003)[:, None] * g
    return v, g / np.linalg.norm(g, axis=1, keepdims=True)


def finer(f, v, faces, where):
    """Edges whose middle lies in ``where`` are split; triangles follow without cracks."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    pairs = np.unique(e, axis=0)
    pairs = pairs[where((v[pairs[:, 0]] + v[pairs[:, 1]]) / 2)]
    at = {(int(a), int(b)): len(v) + i for i, (a, b) in enumerate(pairs)}
    v = np.concatenate([v, (v[pairs[:, 0]] + v[pairs[:, 1]]) / 2])
    out = []
    for a, b, c in faces.tolist():
        m = [at.get((min(p, q), max(p, q))) for p, q in ((a, b), (b, c), (c, a))]
        n = sum(x is not None for x in m)
        if n == 0:
            out.append((a, b, c))
        elif n == 3:
            out += [(a, m[0], m[2]), (m[0], b, m[1]), (m[2], m[1], c), (m[0], m[1], m[2])]
        else:
            while m[0] is None or (n == 2 and m[1] is None):          # turn so that the first (and second) edge is split
                a, b, c, m = b, c, a, [m[1], m[2], m[0]]
            out += [(a, m[0], c), (m[0], b, c)] if n == 1 else [(a, m[0], c), (m[0], b, m[1]), (m[0], m[1], c)]
    v, g = _settle(f, v)
    return v, g, np.array(out)


def fine_parts(p):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    return (x > .25) & (y < .87) & (y > .65) | (y < .075) & (z > .01) | (y > 1.53) & (y < 1.70) & (z > .035)


# the bones of the arm and the leg and the nerves lie where they lay before: only the surface became finer
def surface(f, lo, hi, h):
    """Naive surface nets: one vertex in every cell the surface crosses."""
    ax = [np.arange(a, b, h) for a, b in zip(lo, hi)]
    v = np.stack([f(np.stack(np.meshgrid(ax[0], ax[1], [z], indexing="ij"), -1)[:, :, 0]) for z in ax[2]], -1)
    corner = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    c = np.stack([v[i:v.shape[0] - 1 + i, j:v.shape[1] - 1 + j, k:v.shape[2] - 1 + k] for i, j, k in corner], -1)
    cells = np.argwhere((c < 0).any(-1) & (c >= 0).any(-1))
    ids = -np.ones(c.shape[:3], int)
    ids[tuple(cells.T)] = np.arange(len(cells))
    val = c[tuple(cells.T)]
    acc, n = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(corner[a] - corner[b]).sum() == 1:
                on = (val[:, a] < 0) != (val[:, b] < 0)
                t = val[on, a] / (val[on, a] - val[on, b])
                acc[on] += corner[a] + t[:, None] * (corner[b] - corner[a])
                n[on] += 1
    verts = (cells + acc / n[:, None]) * h + np.array(lo)
    faces = []
    for axis in range(3):
        u, w = [k for k in range(3) if k != axis]
        s = np.moveaxis(v, axis, 0)
        for e in np.argwhere((s[:-1] < 0) != (s[1:] < 0)):
            p = np.zeros(3, int)
            p[axis], p[u], p[w] = e
            if p[u] < 1 or p[w] < 1:
                continue
            quad = []
            for du, dw in ((1, 1), (0, 1), (0, 0), (1, 0)):
                r = p.copy()
                r[u] -= du
                r[w] -= dw
                quad.append(ids[tuple(r)] if (r < ids.shape).all() else -1)
            if min(quad) >= 0:
                faces += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    e = 1e-3
    grad = np.stack([f(verts + e * np.eye(3)[k]) - f(verts - e * np.eye(3)[k]) for k in range(3)], -1)
    grad /= np.linalg.norm(grad, axis=1, keepdims=True)
    faces = np.array(faces)
    a, b, c3 = verts[faces].transpose(1, 0, 2)
    back = (np.cross(b - a, c3 - a) * grad[faces[:, 0]]).sum(1) < 0
    faces[back] = faces[back][:, ::-1]
    return verts, grad, faces


def bones(p):
    """A sketch of the skeleton for orientation; no skull, so that the brain is seen."""
    q = p.copy()
    q[..., 0] = np.abs(q[..., 0])
    parts = []
    add = lambda f, *a: parts.append(f(q, *a))  # noqa: E731
    for i in range(24):                                                   # vertebrae in front of the cord
        y = .985 + i * .0235
        z = np.interp(y, [.98, 1.09, 1.22, 1.34, 1.45, 1.54], [-.030, -.030, -.028, -.022, -.012, .002])
        r = np.interp(y, [.98, 1.54], [.022, .012])
        add(_ball, (0, y, z), (r, .0092, r * .8))
        add(_cone, (0, y, z - .03), (0, y - .008, z - .048), .004, .003)
    add(_cone, (0, .965, -.045), (0, .87, -.062), .030, .008)                # sacrum
    add(_ball, (.082, .955, -.018), (.052, .052, .013))                       # iliac wing
    add(_cone, (.105, .905, .0), (.012, .872, .045), .014, .010)
    add(_cone, (.085, .895, -.02), (.055, .835, -.035), .017, .013)
    for i in range(10):                                                    # ribs: half an ellipse from the spine to the front
        y, w, dp = 1.385 - i * .029, np.interp(i, [0, 4, 9], [.062, .125, .118]), np.interp(i, [0, 4, 9], [.045, .078, .070])
        ang = np.linspace(-1.45, 1.25 if i < 7 else .35, 9)
        pts = [(w * np.cos(t), y - .032 * (t + 1.45) / 2.7, dp * np.sin(t)) for t in ang]
        for u, v in zip(pts[:-1], pts[1:]):
            add(_cone, u, v, .0042, .0042)
    add(_cone, (0, 1.36, .055), (0, 1.22, .083), .012, .010)                  # breastbone
    add(_cone, (.015, 1.385, .045), (.155, 1.405, .0), .0065, .0065)           # collar bone
    add(_ball, (.115, 1.33, -.062), (.034, .055, .007))                       # shoulder blade
    for a in ((_ball, (.172, 1.378, -.008), (.024, .024, .024)), (_cone, (.180, 1.36, -.008), (.256, 1.135, -.004), .0115, .0105), (_cone, (.238, 1.122, -.006), (.282, 1.122, -.002), .013, .013),
              (_cone, (.276, 1.10, .0), (.350, .895, .036), .009, .0095), (_cone, (.255, 1.115, -.014), (.322, .895, .032), .011, .0065), (_cone, (.330, .872, .041), (.355, .868, .043), .010, .010)):
        add(*a)
    for dx, y, _ in FINGERS:       # hand
        k = (.355 + dx, .795, .046)
        add(_cone, (.345 + dx * .55, .858, .043), k, .0045, .005)
        add(_cone, k, (.362 + dx * 1.35, y + .004, .055), .0045, .003)
    add(_cone, (.362, .862, .048), (.424, .783, .070), .005, .0035)
    for a in ((_ball, (.090, .885, -.004), (.023, .023, .023)), (_cone, (.090, .885, -.004), (.132, .858, -.008), .012, .015), (_cone, (.128, .85, -.006), (.102, .53, .004), .0145, .0145),
              (_cone, (.080, .512, -.004), (.122, .512, -.004), .021, .021), (_ball, (.100, .515, .038), (.017, .019, .008)), (_cone, (.082, .478, -.002), (.120, .478, -.002), .018, .018),
              (_cone, (.096, .46, .004), (.094, .095, -.012), .0135, .0115), (_cone, (.134, .455, -.012), (.119, .085, -.022), .0065, .0075), (_cone, (.104, .062, -.02), (.106, .040, -.062), .019, .016),
              (_cone, (.104, .062, -.015), (.110, .048, .035), .017, .013)):
        add(*a)
    for i in range(5):
        x = .095 + i * .0105
        add(_cone, (.103 + (i - 2) * .006, .044, .035), (x, .028, .105 - i * .006), .005, .0045)
        add(_cone, (x, .028, .105 - i * .006), (x + .001, .025, .140 - i * .009), .0042, .0035)
    return np.min(parts, axis=0)


def b64(a, t):
    return base64.b64encode(np.asarray(a).astype(t).tobytes()).decode()


def data() -> dict:
    v, n, f_ = surface(body, (-.46, -.02, -.16), (.46, 1.78, .18), STEP)
    v, n, f_ = finer(body, v, f_, fine_parts)
    if len(v) > 65535:
        raise ValueError("too many points for 16-bit indices")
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
    vb, nb, fb = surface(bones, (-.46, .0, -.12), (.46, 1.56, .16), .0075)
    if len(vb) > 65535:
        raise ValueError("too many points for 16-bit indices")
    pack = lambda v, n, f: {"p": b64(np.round(v * 1e4), "<i2"), "n": b64(np.round(n * 127), "i1"), "f": b64(f, "<u2")}  # noqa: E731
    keys = ("name", "roots", "moves", "feels", "test", "lost", "twin", "eeg")
    nerves = {k: {**dict(zip(keys, TEXT[k])), "lines": c[0], "skin": c[1], "part": c[2], "sites": SITES.get(k, [])} for k, c in COURSE.items()}
    areas = skin.areas(v, n)
    return {"skin": {"nerve": b64(areas["nerve"], "u1"), "root": b64(areas["root"], "u1"), "names": skin.NERVE_AREAS, "roots": skin.ROOT_AREAS, "points": skin.POINTS}, "body": pack(v, n, f_), "bones": pack(vb, nb, fb), "brain": {**{k: m[k] for k in "pfsc"}, "electrodes": m["electrodes"], "sens": m["centers"].index("sensation") + 1, "mot": m["centers"].index("movement") + 1, **place},
            "nerves": nerves, "cord_line": CORD, "plexus": PLEXUS, "cord": cord.data(), "event": event.data(), "event_kid": event_kid.data(), "whole": whole.data(), "line": line.data(), "joint": json.loads((ROOT / "scripts/nerve_joint.json").read_text(encoding="utf-8")), "auto": {**veg.data(), "stand": json.loads((ROOT / "scripts/nerve_stand_samples.json").read_text())}, "ear": {**ear.data(), "real": json.loads((ROOT / "scripts/nerve_ear_samples.json").read_text())}, "enmg": {**enmg.data(), "samples": json.loads((ROOT / "scripts/nerve_enmg_samples.json").read_text())}, "vessels": {**ves.data(), "t": ves.b64(ves.territories(ves.mesh()))}, "cauda": CAUDA, "spots": spots, "ways": ways, "exam": exam_data(), "review": review_items(), "ills": [dict(zip(("name", "places", "onset", "typical", "proof", "eeg", "urgent"), c)) for c in CONDITIONS] + syn.data(), "cases": json.loads(CASES.read_text(encoding="utf-8")) if CASES.exists() else []}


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
    out = {}
    for k, (name, text) in items.items():
        h, was = fingerprint(name + text), said.get(k, {})
        same = was.get("h") == h
        out[k] = {"name": name, "text": text, "h": h, "ok": same and was.get("state") == "ok", "fix": was.get("text", "") if same and was.get("state") == "fix" else ""}
    return out


def main(out: Path) -> None:
    html = (ROOT / "scripts/nerve_page.html").read_text(encoding="utf-8")
    lic = (OUT / "BRAIN_LICENSES.txt").read_text(encoding="utf-8")
    rules = (ROOT / "scripts/nerve_exam.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_exam_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_skin.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_skin_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_fit.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_fit_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_cord.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_cord_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_vessels.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_vessels_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_enmg.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_enmg_waves.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_enmg_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_ear.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_ear_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_auto.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_auto_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_event.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_event_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_whole.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_whole_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_line.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_line_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_syn.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_syn_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_joint_ui.js").read_text(encoding="utf-8") + (ROOT / "scripts/nerve_sum.js").read_text(encoding="utf-8").split("if(typeof module")[0] + (ROOT / "scripts/nerve_sum_ui.js").read_text(encoding="utf-8")
    fill = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")  # noqa: E731
    out.write_text(html.replace("/*EXAM*/", rules).replace("/*DATA*/null", fill(data())).replace("/*LICENSES*/null", fill(lic)), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
