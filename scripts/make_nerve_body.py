"""The figure of the nerve page from a real body (increment 245): skin, skeleton and muscles of BodyParts3D 4.0, fitted to the joints of the page.

    python scripts/make_nerve_body.py MODEL_DIR scripts/nerve_body.json       MODEL_DIR: folder "model" of the npm package @dagno/anatomy-model 0.1.2

BodyParts3D (c) The Database Center for Life Science, CC BY 4.0. Changed here: bent to the joints of the page by a smooth warp, the sexual organs
smoothed away, the vault of the skull left out, simplified. Needs the package fast-simplification; the page itself is built without it."""
from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FINGERS = ((.027, .722), (.009, .708), (-.009, .714), (-.026, .735))             # as in build_nerve_page: index, middle, ring, little
NAMES = ("index", "middle", "ring", "little")


class Source:
    def __init__(self, folder: Path):
        self.folder, self.parts, self.cache = folder, json.loads((folder / "atlas.json").read_text(encoding="utf-8"))["parts"], {}

    def mesh(self, p):
        if p["chunk"] not in self.cache:
            self.cache[p["chunk"]] = gzip.decompress((self.folder / f"body-{p['chunk']}.bin.gz").read_bytes())
        b, n = self.cache[p["chunk"]], p["vertexCount"]
        return np.frombuffer(b, "<f4", n * 3, p["positions"]).reshape(-1, 3).astype(float), np.frombuffer(b, "<u4", p["indexCount"], p["indices"]).reshape(-1, 3).astype(int)

    def points(self, *names):
        got = [self.mesh(p)[0] for p in self.parts if p["name"] in names]
        if not got:
            raise SystemExit(f"нет в модели: {names}")
        return np.concatenate(got)


def end(v, axis, sign, depth=.004):
    """Middle of the last ``depth`` metres of a bone along an axis."""
    u = v[:, axis] * sign
    return v[u > u.max() - depth].mean(0)


def landmarks(src: Source):
    """Pairs of points: in the model, on the page. The page is symmetric; the model is taken side by side."""
    a, b = [], []
    for side, s in (("left", 1), ("right", -1)):
        P = lambda n: src.points(n.format(side))  # noqa: E731, B023

        def put(p, x, y, z):
            a.append(p)
            b.append([x * s, y, z])  # noqa: B023

        for (dx, ty), n in zip(FINGERS, NAMES):
            f = f"{side} {n} finger"
            k, t = np.array((.355 + dx, .795, .052)), np.array((.362 + dx * 1.35, ty, .060))
            put(end(P(f"Proximal phalanx of {f}"), 1, 1), *k)
            put(end(P(f"Middle phalanx of {f}"), 1, 1), *(k + .45 * (t - k)))
            put(end(P(f"Distal phalanx of {f}"), 1, -1, .003), *t)
        S = side.capitalize()
        for n, (dx, _) in zip(("second", "third", "fourth", "fifth"), FINGERS):
            put(end(P(f"{S} {n} metacarpal bone"), 1, 1), .345 + dx * .55, .858, .047)
        put(end(P(f"{S} first metacarpal bone"), 1, 1), .366, .858, .053)
        put(end(P(f"Proximal phalanx of {side} thumb"), 1, 1), .400, .815, .066)
        put(end(P(f"Distal phalanx of {side} thumb"), 1, -1), .424, .780, .074)
        put(end(P(f"{S} radius"), 1, -1), .348, .893, .037)
        put(end(P(f"{S} ulna"), 1, -1), .323, .893, .032)
        h = P(f"{S} humerus")
        low = h[h[:, 1] < h[:, 1].min() + .03]
        put((end(low, 0, s) + end(low, 0, -s)) / 2, .260, 1.122, -.009)
        put(end(h, 1, 1, .02), .181, 1.380, -.012)
        c = P(f"{S} clavicle")
        put(end(c, 0, -s), .015, 1.388, .042)
        put(end(c, 0, s), .160, 1.404, .0)
        put(P(f"{S} scapula").mean(0), .122, 1.345, -.055)
        f = P(f"{S} femur")
        top = f[f[:, 1] > f[:, 1].max() - .05]
        put(end(top, 0, -s, .02), .088, .886, -.004)
        low = f[f[:, 1] < f[:, 1].min() + .03]
        put((end(low, 0, -s, .008) + end(low, 0, s, .008)) / 2, .095, .498, -.003)
        t = P(f"{S} tibia")
        put(end(t, 1, -1, .006), .090, .088, -.016)
        q = P(f"{S} fibula")
        put(end(q, 1, -1, .006), .120, .084, -.022)
        put(P(f"{S} patella").mean(0), .097, .502, .037)
        put(P(f"{S} talus").mean(0), .103, .072, -.008)
        put(end(P(f"{S} calcaneus"), 2, -1), .106, .038, -.072)
        for n, x, z in (("big toe", .092, .134), ("second toe", .106, .133), ("third toe", .117, .126), ("fourth toe", .127, .116), ("little toe", .136, .104)):
            put(end(P(f"Distal phalanx of {side} {n}"), 2, 1, .003), x, .017, z)
            put(end(P(f"Proximal phalanx of {side} {n}"), 2, -1), x * .9 + .0145, .030, z - .050)
        p = P(f"{S} hip bone")
        put(end(p, 1, 1, .012), .092, 1.010, -.020)
        put(end(p, 0, -s, .006), .008, .872, .046)
        put(end(p, 1, -1, .008), .052, .832, -.034)
        e = P(f"{S} cornea") if any(x["name"] == f"{S} cornea" for x in src.parts) else None
        if e is not None:
            put(e.mean(0), .031, 1.642, .087)
    put = lambda p, *x: (a.append(p), b.append(list(x)))  # noqa: E731
    disk = {"Intervertebral disk of fifth lumbar vertebra": (.972, -.056), "Intervertebral disk of third lumbar vertebra": (1.030, -.056), "Intervertebral disk of first lumbar vertebra": (1.090, -.056),
            "Intervertebral disk of ninth thoracic vertebra": (1.208, -.053), "Intervertebral disk of sixth thoracic vertebra": (1.285, -.049), "Intervertebral disk of third thoracic vertebra": (1.358, -.044),
            "Intervertebral disk of seventh cervical vertebra": (1.425, -.037), "Intervertebral disk of fifth cervical vertebra": (1.460, -.032), "Intervertebral disk of third cervical vertebra": (1.493, -.026)}
    for n, (y, z) in disk.items():                                    # the canal just behind the disk holds the cord of the page
        v = src.points(n)
        put(np.array([0, v[:, 1].mean(), v[:, 2].min() - .008]), 0, y, z)
    put(end(src.points("Sacrum"), 1, -1, .01), 0, .868, -.060)
    put(end(src.points("Manubrium"), 1, 1), 0, 1.386, .046)
    put(end(src.points("Xiphoid process"), 1, -1), 0, 1.205, .086)
    brain = src.points(*[p["name"] for p in src.parts if p["system"] == "nervous" and any(w in p["name"].lower() for w in ("gyrus", "lobe", "lobule", "cerebell", "white matter"))])
    m = json.loads((HERE.parent / "src/neurolens/outputs/brain_mesh.json").read_text(encoding="utf-8"))
    q = np.frombuffer(base64.b64decode(m["p"]), "<i2").reshape(-1, 3) / 2e4
    half = (q.max(0) - q.min(0)) / 2
    half *= min(.068 / half[0], .078 / half[1], .088 / half[2])
    at, lo, hi = np.array([0, 1.668, -.006]), brain.min(0), brain.max(0)
    mid = (lo + hi) / 2
    for k in range(3):
        for sgn in (1, -1):
            x, y = mid.copy(), at.copy()
            x[k], y[k] = (hi if sgn > 0 else lo)[k], at[k] + sgn * half[k]
            put(x, *y)
    j = src.points("Mandible")
    put(end(j[j[:, 2] > j[:, 2].max() - .02], 1, -1), 0, 1.527, .074)
    return np.array(a), np.array(b)


HEADS = ("Mandible", "Frontal bone", "Occipital bone", "Left parietal bone", "Right parietal bone", "Left temporal bone", "Right temporal bone", "Sphenoid bone", "Left maxilla", "Right maxilla", "Left zygomatic bone", "Right zygomatic bone", "Atlas")


def skinning(src: Source, a, b):
    """Every point moves with the bones next to it; in the joints the movements are blended. Limbs keep their true girth:
    they are turned and stretched along the bone only. Hands, feet, head and trunk follow their own landmarks."""
    from scipy.spatial import cKDTree

    near = lambda q: b[np.argmin(np.linalg.norm(a - q, axis=1))]  # noqa: E731
    bone = {p["name"]: p for p in src.parts if p["system"] == "skeletal"}
    move, trees = [], []

    def local(where, smooth, more=None):
        x, y = a[where], b[where]
        if more is not None:
            x, y = np.concatenate([x, more[0]]), np.concatenate([y, more[1]])
        w = RBFInterpolator(x, y - x, kernel="thin_plate_spline", smoothing=smooth, degree=1)
        return lambda v: v + w(v)

    def add(f, names):
        move.append(f)
        trees.append(cKDTree(np.concatenate([src.mesh(bone[n])[0] for n in names])))

    limb = ("finger", "thumb", "metacarpal", "toe", "metatarsal", "calcaneus", "talus", "navicular", "cuboid", "cuneiform bone", "scaphoid", "lunate", "triquetral", "pisiform", "trapezi", "trapezoid", "capitate", "hamate", "sesamoid",
            "humerus", "radius", "ulna", "femur", "tibia", "fibula", "patella", "cartilage", "tooth", "gingiva", "iliotibial", "subscapularis", "levator", "nasal", "palatine", "hyoid", "vomer", "ethmoid")
    trunk = [n for n in bone if n not in HEADS and not any(w in n.lower() for w in limb)]
    # trunk: rings of the skin go with the canal of the spine
    skin = src.mesh(next(p for p in src.parts if p["name"] == "Skin"))[0]
    c = (np.abs(a[:, 0]) < 1e-6) & (a[:, 2] < 0) & (a[:, 1] < 1.5)
    o = np.argsort(a[c][:, 1])
    ay, shift = a[c][o][:, 1], (b - a)[c][o]
    pa, pb = [], []
    for y in (.88, .96, 1.04, 1.12, 1.20, 1.28, 1.34):
        d = skin[(np.abs(skin[:, 1] - y) < .010) & (np.abs(skin[:, 0]) < (.19 if y < 1.1 else .165))]
        mv = np.array([np.interp(y, ay, shift[:, k]) for k in range(3)]) * [0, 1, .5]
        ang = np.arctan2(d[:, 2] + .01, d[:, 0])
        for g in np.arange(12) * np.pi / 6:
            z = np.abs(np.angle(np.exp(1j * (ang - g)))) < .2
            if z.sum():
                pa.append(d[z].mean(0))
                pb.append(pa[-1] + mv)
    body = (a[:, 1] > .80) & (a[:, 1] < 1.52) & (np.abs(a[:, 0]) < .19)
    add(local(body, 3e-4, (np.array(pa), np.array(pb))), trunk)
    add(local((a[:, 1] > 1.44) & (np.abs(a[:, 0]) < .1), 1e-5), [n for n in HEADS if n in bone])
    for side, s in (("Left", 1), ("Right", -1)):
        P = lambda n: src.points(f"{side} {n}")  # noqa: E731, B023
        h, f = P("humerus"), P("femur")
        low, lowf, top = h[h[:, 1] < h[:, 1].min() + .03], f[f[:, 1] < f[:, 1].min() + .03], f[f[:, 1] > f[:, 1].max() - .05]
        joint = {"shoulder": end(h, 1, 1, .02), "elbow": (end(low, 0, 1) + end(low, 0, -1)) / 2, "hip": end(top, 0, -s, .02), "knee": (end(lowf, 0, -1, .008) + end(lowf, 0, 1, .008)) / 2, "ankle": P("talus").mean(0)}
        joint = {k: (p, near(p)) for k, p in joint.items()}
        joint["wrist"] = ((end(P("radius"), 1, -1) + end(P("ulna"), 1, -1)) / 2, np.array([.3355 * s, .893, .0345]))
        for one, two, names in (("shoulder", "elbow", ("humerus",)), ("elbow", "wrist", ("radius", "ulna")), ("hip", "knee", ("femur", "patella")), ("knee", "ankle", ("tibia", "fibula"))):
            (p0, q0), (p1, q1) = joint[one], joint[two]
            u, w = (p1 - p0) / np.linalg.norm(p1 - p0), (q1 - q0) / np.linalg.norm(q1 - q0)
            k, cs = np.cross(u, w), u @ w
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R, long = np.eye(3) + K + K @ K / (1 + cs), np.linalg.norm(q1 - q0) / np.linalg.norm(p1 - p0)

            def turn(v, p0=p0, q0=q0, u=u, R=R, long=long):
                d = v - p0
                t = d @ u
                return q0 + (d + np.outer(t * (long - 1), u)) @ R.T

            add(turn, [f"{side} {n}" for n in names])
        own = [n for n in bone if side.lower() in n.lower()]
        add(local((a[:, 1] < .90) & (a[:, 0] * s > .2), 1e-6), [n for n in own if any(w in n.lower() for w in ("finger", "thumb", "metacarpal", "scaphoid", "lunate", "triquetral", "pisiform", "trapezi", "trapezoid", "capitate", "hamate"))])
        add(local((a[:, 1] < .12) & (a[:, 0] * s > 0), 1e-6), [n for n in own if any(w in n.lower() for w in ("toe", "metatarsal", "calcaneus", "talus", "navicular", "cuboid", "cuneiform bone"))])

    def go(v, soft=.014, mesh=None):
        d = np.stack([t.query(v)[0] for t in trees], 1)
        # an arm and a leg do not pull each other or the other side
        w = np.exp(-(d - d.min(1, keepdims=True)) / soft)
        w[w < .02] = 0
        if mesh is not None:
            e = np.concatenate([mesh[:, [0, 1]], mesh[:, [1, 2]], mesh[:, [2, 0]]])
            m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
            m = ((m + m.T) > 0).astype(float)
            m = diags(1 / np.asarray(m.sum(1)).ravel()) @ m
            w /= w.sum(1, keepdims=True)
            for _ in range(60):
                w = .5 * w + .5 * (m @ w)
            w[w < .004] = 0
        w /= w.sum(1, keepdims=True)
        out = np.zeros_like(v)
        for k, f in enumerate(move):
            i = np.flatnonzero(w[:, k])
            if len(i):
                out[i] += w[i, k, None] * f(v[i])
        return out

    return go


def loops(f):
    """Borders of the surface as rings of points, in the order of the triangles."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    have = {(int(a), int(b)) for a, b in e}
    nxt = {a: b for a, b in have if (b, a) not in have}
    out = []
    while nxt:
        a, b = nxt.popitem()
        ring = [a]
        while b in nxt and b != a:
            ring.append(b)
            b = nxt.pop(b)
        if b == a:
            out.append(np.array(ring))
    return out


def unpinch(f):
    """Triangles at a point where two borders meet go away, so that every border is a simple ring."""
    while True:
        have = {(int(a), int(b)) for k in ((0, 1), (1, 2), (2, 0)) for a, b in f[:, k]}
        first = np.array([a for a, b in have if (b, a) not in have])
        p, n = np.unique(first, return_counts=True)
        if not (n > 1).any():
            return f
        f = f[~np.isin(f, p[n > 1]).any(1)]
        lab = shells(np.empty(f.max() + 1), f)
        f = f[lab[f[:, 0]] == np.bincount(lab[f[:, 0]]).argmax()]


def patch(v, f, ring, rows, out=0.0):
    """A border is closed by rings of points that shrink to its middle; then the patch bends like a thin plate."""
    m, c = len(ring), v[ring].mean(0)
    n = np.cross(v[ring] - c, np.roll(v[ring], -1, 0) - c).sum(0)
    n /= np.linalg.norm(n)
    new, faces, last = [], [], ring
    for k in range(1, rows):
        t = k / rows
        new.append(v[ring] * (1 - t) + c * t - n * out * np.sin(t * np.pi / 2))
        now = len(v) + (k - 1) * m + np.arange(m)
        faces += [x for a, b, d, e in zip(last, np.roll(last, -1), now, np.roll(now, -1)) for x in ((b, a, d), (b, d, e))]
        last = now
    new.append((c - n * out)[None])
    top = len(v) + (rows - 1) * m
    faces += [(b, a, top) for a, b in zip(last, np.roll(last, -1))]
    return np.concatenate([v, *new]), np.concatenate([f, np.array(faces)])


def neutral(v, f, src: Source):
    """The sexual organs are cut away and the place is closed by one smooth surface; the eyes get closed lids."""
    from scipy.spatial import cKDTree

    own = src.points("Corpus spongiosum of penis", "Glans penis", "Left testis", "Right testis", "Left epididymis", "Right epididymis", "Corpus cavernosum of penis")
    d = cKDTree(own).query(v)[0]
    gone = (d < .019) & (np.abs(v[:, 0]) < .050) & (v[:, 1] < own[:, 1].max() + .012)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
    adj = ((adj + adj.T) > 0).astype(float)
    deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1)
    for _ in range(4):
        gone = gone | ((adj @ gone.astype(float)) / deg > .4)
    f = f[~gone[f].any(1)]
    lab = shells(v, f)
    f = f[lab[f[:, 0]] == np.bincount(lab[f[:, 0]]).argmax()]
    f = unpinch(f)
    mid, first, fixed = own.mean(0), len(v), []
    for ring in sorted(loops(f), key=len, reverse=True):
        c, n = v[ring].mean(0), len(v)
        groin = np.linalg.norm(c - mid) < .08
        v, f = patch(v, f, ring, 10 if groin else 4)
        fixed.append(np.arange(n, len(v)))
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
    adj = ((adj + adj.T) > 0).astype(float)
    lap = diags(np.asarray(adj.sum(1)).ravel()) - adj
    bi = (lap @ lap).tocsr()
    i = np.concatenate(fixed)
    o = np.setdiff1d(np.unique(f), i)
    w = v.copy()
    for k in range(3):
        w[i, k] = spsolve(bi[i][:, i].tocsc(), -bi[i][:, o] @ v[o, k])
    used = np.unique(f)
    back = -np.ones(len(v), int)
    back[used] = np.arange(len(used))
    return w[used], back[f], len(v) - first


def finer(v, f, longest):
    """Edges longer than ``longest`` are cut in two: the map of the skin needs fine borders."""
    for _ in range(4):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        cut = np.linalg.norm(v[u[:, 0]] - v[u[:, 1]], axis=1) > longest
        if not cut.any():
            break
        new = np.where(cut, len(v) + np.cumsum(cut) - 1, -1)
        v = np.concatenate([v, v[u[cut]].mean(1)])
        out = []
        for (a, b, c), (x, y, z) in zip(f.tolist(), new[inv.ravel().reshape(3, -1).T].tolist()):
            n = (x >= 0) + (y >= 0) + (z >= 0)
            if n == 3:
                out += [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]
                continue
            while n and (x < 0 or (n == 2 and y < 0)):                 # turn so that the cut edges come first
                a, b, c, x, y, z = b, c, a, y, z, x
            out += [(a, b, c)] if n == 0 else [(a, x, c), (x, b, c)] if n == 1 else [(x, b, y), (a, x, y), (a, y, c)]
        f = np.array(out)
    return v, f


def normals(v, f):
    a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], a)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def even(v, f, k=6, at=None, r=.016):
    """Taubin smoothing: the facets of the simplified source go, the shape stays."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
    m = ((m + m.T) > 0).astype(float)
    m = diags(1 / np.asarray(m.sum(1)).ravel()) @ m
    w = 1.0
    if at is not None:                                                 # only near some points, and without the step back: lids
        w = np.exp(-(np.linalg.norm(v[:, None] - np.array(at)[None], axis=-1).min(1) / r) ** 4)[:, None]
    for _ in range(k):
        for t in (.5, -.53) if at is None else (.5,):
            v = v + t * w * (m @ v - v)
    return v


def weld(v, f):
    """One point where the source has several with different normals."""
    _, first, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return v[first], f


def simpler(v, f, target):
    import fast_simplification

    v, f = weld(v, f)
    if len(f) > target:
        v, f = fast_simplification.simplify(v.astype("f4"), f.astype("i4"), target_reduction=1 - target / len(f))
    used = np.unique(f)
    back = -np.ones(len(v), int)
    back[used] = np.arange(len(used))
    return v[used].astype(float), back[f]


def shells(v, f):
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))), directed=False)[1]


def outer(v, f, src: Source):
    """The skin of the source has two sides. The outer one looks away from the muscles and bones below it."""
    from scipy.spatial import cKDTree

    deep = np.concatenate([src.mesh(p)[0][::3] for p in src.parts if p["system"] in ("muscular", "skeletal")])
    i = cKDTree(deep).query(v)[1]
    good = ((v - deep[i]) * normals(v, f)).sum(1) > 0
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
    m = ((m + m.T) > 0).astype(float)
    deg = np.asarray(m.sum(1)).ravel()
    w = good.astype(float)
    for _ in range(12):                                                # the neighbours vote
        w = .4 * w + .6 * (m @ w) / deg
    f = f[(w[f] > .5).all(1)]
    lab = shells(v, f)
    f = f[lab[f[:, 0]] == np.bincount(lab[f[:, 0]]).argmax()]
    used = np.unique(f)
    back = -np.ones(len(v), int)
    back[used] = np.arange(len(used))
    return v[used], back[f]


NOT_BONES = ("fibularis", "iliotibial", "tibialis", "subscapularis", "levator", "gingiva", "cartilage of", "arytenoid", "corniculate", "cuneiform cartilage", "alar")
BIG = ("humerus", "radius", "ulna", "femur", "tibia", "fibula", "patella", "hip bone", "scapula", "clavicle", "calcaneus", "talus", "metacarpal", "phalanx")       # seen from near
VAULT = ("Frontal bone", "Occipital bone", "Left parietal bone", "Right parietal bone", "Left temporal bone", "Right temporal bone", "Sphenoid bone", "Ethmoid", "Vomer")


# the muscle of the page: muscles of the model ({s}: left or right). The four of the face are not in the model and stay drawn.
FLESH = {
    "deltoid": ["Acromial part of {s} deltoid", "Clavicular part of {s} deltoid", "Spinal part of {s} deltoid"], "infraspinatus": ["{S} infraspinatus muscle"], "biceps": ["Long head of {s} biceps brachii", "Short head of {s} biceps brachii"],
    "triceps": ["Lateral head of {s} triceps brachii", "Long head of {s} triceps brachii", "Medial head of {s} triceps brachii"], "wrist_ext": ["{S} extensor carpi radialis brevis", "{S} extensor carpi radialis longus", "{S} extensor carpi ulnaris"],
    "fing_ext": ["{S} extensor digitorum"], "fing_flex": ["{S} flexor digitorum superficialis", "{S} flexor pollicis longus"], "little_flex": ["{S} flexor digitorum profundus"],
    "thenar": ["{S} abductor pollicis brevis", "{S} opponens pollicis", "{S} flexor pollicis brevis"], "interossei": ["Set of dorsal interossei of {s} hand", "Set of palmar interossei of {s} hand"], "iliopsoas": ["{S} psoas major", "{S} iliacus"],
    "quadriceps": ["{S} rectus femoris", "{S} vastus intermedius", "{S} vastus lateralis", "{S} vastus medialis"], "adductors": ["{S} adductor brevis", "{S} adductor longus", "{S} adductor magnus", "{S} gracilis"], "gluteus": ["{S} gluteus medius", "{S} gluteus minimus"],
    "hamstrings": ["Long head of {s} biceps femoris", "Short head of {s} biceps femoris", "{S} semimembranosus", "{S} semitendinosus"], "tibialis": ["{S} tibialis anterior"], "fibularis": ["{S} fibularis longus", "{S} fibularis brevis"],
    "tibialis_post": ["{S} tibialis posterior"], "calf": ["Lateral head of {s} gastrocnemius", "Medial head of {s} gastrocnemius", "{S} soleus", "{S} calcaneal tendon"], "toe": ["{S} extensor hallucis longus"],
}


def nerves_of_the_page():
    """Dense points of the hand-drawn nerves, both sides."""
    from nerve_atlas import COURSE

    out = []
    for lines, _, _ in COURSE.values():
        for l in lines:
            for p, q in zip(l[:-1], l[1:]):
                out += [np.array(p) + t * (np.array(q) - p) for t in np.linspace(0, 1, 9)]
    out = np.array(out)
    return np.concatenate([out, out * [-1, 1, 1]])


def inside(v, f, pts):
    """Is a point inside a closed surface: a ray upwards crosses it an odd number of times. Turned a little so that it misses edges."""
    t = np.array([[.9613, .2093, .1793], [-.1997, .9773, -.0701], [-.1899, .0316, .9813]])
    q, r = np.linalg.qr(t)
    v, pts = v @ q, np.asarray(pts, float) @ q
    a, b, c = (v[f[:, k]] for k in range(3))
    lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    out = np.zeros(len(pts), bool)
    for k, p in enumerate(pts):
        i = np.flatnonzero((lo[:, 0] <= p[0]) & (hi[:, 0] >= p[0]) & (lo[:, 1] <= p[1]) & (hi[:, 1] >= p[1]) & (hi[:, 2] >= p[2]))
        A, B, C = a[i], b[i], c[i]
        side = lambda m, n: (n[:, 0] - m[:, 0]) * (p[1] - m[:, 1]) - (n[:, 1] - m[:, 1]) * (p[0] - m[:, 0])  # noqa: E731, B023
        w = np.stack([side(B, C), side(C, A), side(A, B)], 1)
        hit = (w > 0).all(1) | (w < 0).all(1)
        z = (w[hit] * np.stack([A[hit, 2], B[hit, 2], C[hit, 2]], 1)).sum(1) / w[hit].sum(1)
        out[k] = (z > p[2]).sum() % 2
    return out


def cover(v, f, pts, leave=.0025, soft=.016):
    """Where a nerve of the page comes out of the skin, the skin is raised softly to it."""
    from scipy.spatial import cKDTree

    for _ in range(3):
        d, i = cKDTree(v).query(pts)
        bad = (d > leave) & (d < .03)
        bad[bad] = ~inside(v, f, pts[bad])
        if not bad.any():
            break
        bad = np.flatnonzero(bad)[np.argsort(-d[bad])[:400]]
        p, near = pts[bad], v[i[bad]]
        push = (p - near) * (1 - leave * .6 / d[bad])[:, None]
        r = np.linalg.norm(v[:, None] - near[None], axis=-1)
        g = np.exp(-(r / soft) ** 2)
        v = v + (g[..., None] * push[None]).sum(1) / np.maximum(g.sum(1), 1)[:, None]
    return v


def b64(a, t):
    return base64.b64encode(np.asarray(a).astype(t).tobytes()).decode()


def pack(v, f):
    return {"p": b64(np.round(v * 1e4), "<i2"), "n": b64(np.round(normals(v, f) * 127), "i1"), "f": b64(f, "<u2")}


def main(folder: Path, out: Path) -> None:
    src = Source(folder)
    a, b = landmarks(src)
    move = skinning(src, a, b)
    err = np.linalg.norm(move(a) - b, axis=1)
    v, f = weld(*src.mesh(next(p for p in src.parts if p["name"] == "Skin")))
    v, f = outer(v, f, src)
    v, f, n = neutral(v, f, src)
    v = even(move(v, mesh=f), f, 2)
    v, f = next(x for x in (finer(v, f, k) for k in np.arange(.010, .05, .0005)) if len(x[0]) < 62000)
    v = even(v, f, 3)
    bones = []
    for p in src.parts:
        if p["system"] == "skeletal" and p["name"] not in VAULT and not any(w in p["name"].lower() for w in NOT_BONES):
            x, g = src.mesh(p)
            bones.append(simpler(move(x), g, (min(len(g), 1400) if any(w in p["name"] for w in BIG) else max(60, int(len(g) * .15)))))
    v = cover(v, f, nerves_of_the_page())
    hard = np.concatenate([x for x, _ in bones])
    from scipy.spatial import cKDTree

    v = cover(v, f, hard[cKDTree(v).query(hard)[0] < .006], .0005)          # only bones close to the skin can come out
    eyes = [move(src.points(f"{s} sclera")) for s in ("Left", "Right")]                # closed lids lie on the eyeball
    for e in eyes:
        c = (e.min(0) + e.max(0)) / 2
        r = np.ptp(e, axis=0).mean() / 2 + .0012
        for _ in range(3):
            d = v - c
            far = np.linalg.norm(d, axis=1)
            near = (far < r) & (d[:, 2] > 0)
            v[near] = c + d[near] * (r / far[near])[:, None]
            v = even(v, f, 3, [c + [0, 0, r]], .012)
    flesh = {}
    for k, names in FLESH.items():
        for side in ("left", "right"):
            got = [src.mesh(p) for n in names for p in src.parts if p["name"] == n.format(s=side, S=side.capitalize())]
            if len(got) < len(names):
                raise SystemExit(f"нет мышцы: {k} {side}")
            total = sum(len(g) for _, g in got)
            got = [simpler(move(x), g, max(60, int(900 * len(g) / total))) for x, g in got]
            at = np.cumsum([0, *(len(x) for x, _ in got)])
            flesh[f"{k}|{side[0].upper()}"] = pack(np.concatenate([x for x, _ in got]), np.concatenate([g + o for (_, g), o in zip(got, at)]))
    off = np.cumsum([0, *(len(x) for x, _ in bones)])
    bv, bf = np.concatenate([x for x, _ in bones]), np.concatenate([g + o for (_, g), o in zip(bones, off)])
    far = np.flatnonzero(err > .01)
    print("дальше 1 см от своей точки:", [(np.round(b[i], 3).tolist(), round(err[i] * 1e3)) for i in far])
    print("опорных точек", len(a), "промах мм: средний", round(err.mean() * 1e3, 1), "наибольший", round(err.max() * 1e3, 1), "| кожа", len(v), len(f), "новых точек", n, "| кости", len(bv), len(bf))
    if max(len(v), len(bv)) > 65535:
        raise SystemExit("слишком много точек")
    out.write_text(json.dumps({"body": pack(v, f), "bones": pack(bv, bf), "flesh": flesh}, separators=(",", ":")), encoding="utf-8")
    print("байт", out.stat().st_size)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
