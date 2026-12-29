"""Teaching page "from the hand to the cortex": a drawn body, the main nerves, the spinal cord and the average cortex (increment 178).

    python scripts/build_nerve_page.py OUT.html

One file, no network. The body and the nerves are drawn by hand from simple shapes: a scheme, not an anatomical atlas.
The page is not part of the case page and reads no recordings.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/neurolens/outputs"
STEP = 0.0125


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


def body(p):
    """Signed distance to the figure; metres, x to the patient's left, y up, z forward."""
    q = p.copy()
    q[..., 0] = np.abs(q[..., 0])
    trunk = [(_ball(q, (0, 1.24, 0), (.165, .20, .105)), .05), (_ball(q, (0, 1.06, .005), (.135, .17, .092)), .06), (_ball(q, (0, .93, -.005), (.165, .115, .112)), .05),
             (_cone(q, (0, 1.385, -.012), (.155, 1.385, -.01), .058, .05), .05), (_cone(q, (0, 1.40, -.015), (0, 1.53, .0), .056, .052), .035)]
    d = trunk[0][0]
    for x, k in trunk[1:]:
        d = _join(d, x, k)
    d = _join(d, _ball(q, (0, 1.655, -.005), (.078, .098, .100)), .025)
    d = _join(d, _ball(q, (0, 1.585, .032), (.052, .062, .062)), .03)
    d = _join(d, _cone(q, (0, 1.625, .093), (0, 1.595, .107), .008, .013), .018)
    d = _join(d, _ball(q, (.078, 1.62, -.004), (.012, .030, .018)), .008)
    arm = _join(_cone(q, (.175, 1.375, -.01), (.262, 1.115, -.005), .052, .039), _cone(q, (.262, 1.115, -.005), (.335, .885, .035), .041, .025), .02)
    arm = _join(arm, _ball(q, (.283, 1.05, .008), (.043, .085, .043)), .02)
    arm = _join(arm, _ball(q, (.352, .825, .045), (.040, .052, .019)), .018)
    for dx, y, r in ((-.027, .722, .0085), (-.009, .708, .0088), (.009, .714, .0085), (.026, .735, .0078)):
        arm = _join(arm, _cone(q, (.355 + dx, .795, .046), (.362 + dx * 1.35, y, .055), r + .002, r), .008)
    arm = _join(arm, _cone(q, (.325, .85, .05), (.288, .775, .082), .013, .0095), .012)
    d = _join(d, arm, .03)
    leg = _join(_cone(q, (.088, .87, -.005), (.098, .50, .0), .086, .054), _cone(q, (.098, .50, .0), (.102, .10, -.022), .054, .034), .03)
    leg = _join(leg, _ball(q, (.102, .375, -.028), (.052, .115, .054)), .03)
    leg = _join(leg, _cone(q, (.102, .055, -.045), (.115, .034, .125), .037, .027), .03)
    return _join(d, leg, .025)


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


# The patient's left side; the right one is a mirror. Points run from the far end towards the spine.
NERVES = {
    "median": [[.352, .725, .06], [.35, .80, .058], [.333, .875, .048], [.300, .99, .038], [.262, 1.11, .028], [.222, 1.24, .008], [.185, 1.335, .0], [.125, 1.405, .0], [.06, 1.43, -.012], [.008, 1.45, -.03]],
    "ulnar": [[.392, .755, .052], [.368, .82, .046], [.345, .885, .03], [.292, 1.01, .006], [.247, 1.115, -.026], [.212, 1.24, -.008], [.18, 1.332, -.006], [.12, 1.395, -.004], [.05, 1.41, -.016], [.008, 1.425, -.032]],
    "radial": [[.305, .80, .072], [.330, .87, .055], [.318, .97, .04], [.292, 1.10, .015], [.262, 1.20, -.028], [.205, 1.31, -.03], [.13, 1.40, -.012], [.055, 1.42, -.018], [.008, 1.437, -.032]],
    "tibial": [[.112, .028, .10], [.092, .045, .0], [.083, .095, -.030], [.098, .28, -.045], [.100, .44, -.046], [.099, .52, -.042], [.094, .70, -.045], [.086, .84, -.072], [.055, .93, -.072], [.008, 1.0, -.055]],
    "fibular": [[.118, .058, .10], [.112, .11, .012], [.130, .28, .012], [.138, .44, -.008], [.112, .525, -.036], [.098, .70, -.047], [.089, .84, -.073], [.058, .935, -.073], [.008, 1.012, -.055]],
    "femoral": [[.092, .52, .043], [.088, .68, .058], [.078, .84, .070], [.066, .92, .045], [.035, 1.0, -.012], [.008, 1.04, -.052]],
}
CORD = [[0, .99, -.056], [0, 1.09, -.056], [0, 1.22, -.052], [0, 1.34, -.045], [0, 1.45, -.034], [0, 1.53, -.02], [0, 1.585, -.012]]


def b64(a, t):
    return base64.b64encode(np.asarray(a).astype(t).tobytes()).decode()


def data() -> dict:
    v, n, f = surface(body, (-.46, -.02, -.16), (.46, 1.78, .18), STEP)
    if len(v) > 65535:
        raise ValueError("too many points for 16-bit indices")
    m = json.loads((OUT / "brain_mesh.json").read_text(encoding="utf-8"))
    p = np.frombuffer(base64.b64decode(m["p"]), "<i2").reshape(-1, 3) / 2e4
    cen = np.frombuffer(base64.b64decode(m["c"]), "u1")
    mid, half = (p.max(0) + p.min(0)) / 2, (p.max(0) - p.min(0)) / 2
    s = min(.068 / half[0], .078 / half[1], .088 / half[2])
    place = {"scale": s, "at": [0, 1.668, -.006], "mid": mid.tolist()}
    sens = m["centers"].index("sensation") + 1
    spot = {}
    for side, on in (("left", p[:, 0] > 0), ("right", p[:, 0] < 0)):
        q = p[(cen == sens) & on]
        w = q[np.argmin(np.abs(q[:, 1] - np.quantile(q[:, 1], .72)))]          # the hand lies in the upper part of the strip
        spot[side] = ((w - mid) * s + place["at"]).tolist()
    return {"body": {"p": b64(np.round(v * 1e4), "<i2"), "n": b64(np.round(n * 127), "i1"), "f": b64(f, "<u2")},
            "brain": {**{k: m[k] for k in "pfsc"}, "sens": sens, **place}, "nerves": NERVES, "cord": CORD, "spot": spot}


def main(out: Path) -> None:
    html = (ROOT / "scripts/nerve_page.html").read_text(encoding="utf-8")
    lic = (OUT / "BRAIN_LICENSES.txt").read_text(encoding="utf-8")
    fill = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")  # noqa: E731
    out.write_text(html.replace("/*DATA*/null", fill(data())).replace("/*LICENSES*/null", fill(lic)), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
