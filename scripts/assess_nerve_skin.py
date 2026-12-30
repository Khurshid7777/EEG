"""Untidy drawings of known areas: does the map still name the area? python scripts/assess_nerve_skin.py [OUT.json]
Self-consistency of the page with its own map, not accuracy in patients."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_nerve_page as b  # noqa: E402
import nerve_skin as skin  # noqa: E402

RUN = """const X=require(process.argv[1]),fs=require('fs'),d=JSON.parse(fs.readFileSync(process.argv[2])),P=X.skinPlaces(d.S,d.pos),W=X.skinWeights(d.pos,d.faces);
console.log(JSON.stringify(d.paint.map(l=>{const a=new Uint8Array(W.length);for(const i of l)a[i]=1;return X.rankSkin(P,a,W).slice(0,3).map(h=>[h.id,h.kind])})))"""
v, n, f = b.surface(b.body, (-.46, -.02, -.16), (.46, 1.78, .18), b.STEP)
v, n, f = b.finer(b.body, v, f, b.fine_parts)
a, rng, left = skin.areas(v, n), np.random.default_rng(183), v[:, 0] > 0
paint, want = [], []
for kind, ids, names in (("n", a["nerve"], [x[1] for x in skin.NERVE_AREAS]), ("r", a["root"], skin.ROOT_AREAS)):
    for k in range(1, len(names)):
        pts = np.flatnonzero(left & (ids == k))
        if names[k] == "Половой" or names[k].startswith(("S2", "S3")) or len(pts) < 60:
            continue
        for part, spill in ((1, .01), (.7, .01), (.4, .01), (.7, .02)):
            for _ in range(3):
                seed = v[rng.choice(pts)]                                  # a blob around a random point, `part` of the area
                near = pts[np.argsort(((v[pts] - seed) ** 2).sum(1))[:int(len(pts) * part)]]
                push = v[near] + rng.normal(0, 1, 3) * spill               # the whole drawing slips over the edge
                box = np.flatnonzero(left)
                d = np.array([((push[::3] - v[i]) ** 2).sum(1).min() for i in box[(np.abs(v[box] - push.mean(0)) < np.ptp(push, 0) / 2 + .03).all(1)]])
                sel = box[(np.abs(v[box] - push.mean(0)) < np.ptp(push, 0) / 2 + .03).all(1)][d < .009 ** 2]
                paint.append(sel.tolist())
                want.append((kind + (str(k) if kind == "n" else names[k]) + "|L", part, spill))
with tempfile.TemporaryDirectory() as t:
    p = Path(t) / "d"
    p.write_text(json.dumps({"S": {"nerve": a["nerve"].tolist(), "root": a["root"].tolist(), "names": skin.NERVE_AREAS, "roots": skin.ROOT_AREAS}, "pos": np.round(v, 4).ravel().tolist(), "faces": f.ravel().tolist(), "paint": paint}))
    out = json.loads(subprocess.run(["node", "-e", RUN, str(HERE / "nerve_skin.js"), str(p)], capture_output=True, text=True, check=True).stdout)
for key in ((1, .01), (.7, .01), (.4, .01), (.7, .02)):
    for kind, name in (("n", "нервы"), ("r", "корешки")):
        r = [(w[0], [x[0] for x in o]) for w, o in zip(want, out) if w[1:] == key and w[0][0] == kind]
        print(f"закрашено {key[0]:.0%}, сдвиг {key[1] * 100:.0f} см, {name}: первым {sum(o[:1] == [w] for w, o in r)}/{len(r)}, в первых трёх {sum(w in o for w, o in r)}/{len(r)}")
