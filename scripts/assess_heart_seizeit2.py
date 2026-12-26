"""Increment 167: the frozen heart rate rule at the seizures of SeizeIT2 (OpenNeuro ds005873). docs/preregistration_increment167.md
python scripts/assess_heart_seizeit2.py META.json OUT.json [first N patients, to try the script: prints no results]
META.json: {"size": {key: bytes}, "events": {key of events.tsv: text}}. Only the needed parts of the ECG files are read."""
import collections
import http.client
import json
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
URL = "https://s3.amazonaws.com/openneuro.org/"
PRE_S, POST_S, FAR_S, USUAL_S, PER_FILE = 150.0, 200.0, 600.0, 60.0, 4


def part(key, a, b):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL + key, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=30) as r:
                if r.status != 206:
                    raise OSError(f"status {r.status}")
                return r.read()
        except (OSError, http.client.HTTPException):
            if k == 3:
                raise


def one_file(item):
    from neurolens.layer3_features import heart_rate as H

    key, seizures = item
    who = key.split("/")[1]
    try:
        h = part(key, 0, 256)
        head, ns, nrec, dur = int(h[184:192]), int(h[252:256]), int(h[236:244]), float(h[244:252])
        s = part(key, 256, head)
        g = lambda o, w, i: s[o * ns + i * w:o * ns + (i + 1) * w].decode("latin1").strip()  # noqa: E731
        i = next(k for k in range(ns) if "ECG" in g(0, 16, k).upper() or "EKG" in g(0, 16, k).upper())
        spr = [int(g(216, 8, k)) for k in range(ns)]
        off, size, fs, end = sum(spr[:i]), sum(spr), spr[i] / dur, nrec * dur

        def track(t):
            r0, r1 = max(0, int((t - PRE_S) // dur)), min(nrec, int(np.ceil((t + POST_S) / dur)))
            raw = part(key, head + r0 * size * 2, head + r1 * size * 2)
            x = np.frombuffer(raw, "<i2").reshape(-1, size)[:, off:off + spr[i]].ravel()
            tr = H.rate(x, fs)
            return {"t": tr["t"] + r0 * dur, "bpm": tr["bpm"]}

        out, last = [], -np.inf
        for a, b, kind, vig in sorted(seizures):
            why = "soon after another" if a - last < FAR_S else "too near the start" if a < PRE_S else "after the end of the file" if a >= end else None
            last = max(last, b)
            out.append({"patient": who, "kind": kind, "vigilance": vig, "length": b - a, **({"skipped": why} if why else H.rise(track(a), a, b))})
        far = [t for t in np.arange(PRE_S, end - POST_S, 60.0) if all(t + USUAL_S < a - FAR_S or t > b + FAR_S for a, b, *_ in seizures)]
        rng = np.random.default_rng([0, *key.encode()])
        for t in rng.permutation(far)[:PER_FILE]:
            out.append({"patient": who, "kind": "ordinary", **H.rise(track(t), t, t + USUAL_S)})
        return out
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return [{"patient": who, "kind": "error", "file": key.rsplit("/", 1)[1], "error": f"{type(exc).__name__}: {exc}"}]


def main(argv):
    from assess_heart_rate import ratio, share

    meta = json.loads(Path(argv[0]).read_text())
    files = {}
    for k, txt in meta["events"].items():
        rows = [ln.split("\t") for ln in txt.strip().split("\n")]
        sz = [(float(r["onset"]), float(r["onset"]) + float(r["duration"]), r["eventType"], r["vigilance"])
              for r in (dict(zip(rows[0], x)) for x in rows[1:]) if r["eventType"].startswith("sz")]
        ecg = k.replace("/eeg/", "/ecg/").replace("_events.tsv", "_ecg.edf")
        if sz and ecg in meta["size"]:
            files[ecg] = sz
    items = sorted(files.items())
    if len(argv) > 2:
        few = sorted({k.split("/")[1] for k, _ in items})[:int(argv[2])]
        items = [x for x in items if x[0].split("/")[1] in few]
    with ProcessPoolExecutor(12) as pool:                # most of the time is spent waiting for the network
        rows = [r for x in pool.map(one_file, items, chunksize=2) for r in x]
    errors = [r for r in rows if r["kind"] == "error"]
    if len(argv) > 2:
        print(len(items), "files", len(rows), "moments", errors[:3], collections.Counter(r.get("skipped") for r in rows))
        return
    sz = [r for r in rows if r["kind"].startswith("sz") and "skipped" not in r]
    usual = [r for r in rows if r["kind"] == "ordinary"]
    up = lambda rs: [(r["patient"], r["state"] == "rise") for r in rs if r["state"] != "unreadable"]  # noqa: E731
    by = lambda f: {k: share(up([r for r in sz if r[f] == k])) for k, _ in collections.Counter(r[f] for r in sz).most_common()}  # noqa: E731
    most = collections.defaultdict(list)
    for p, v in up(sz):
        most[p].append(v)
    s1, s2, s3, s4 = share([(r["patient"], r["state"] != "unreadable") for r in sz]), share(up(usual)), share(up(sz)), ratio(up(sz), up(usual))
    res = {"files": len(items), "errors": errors, "skipped": dict(collections.Counter(r["skipped"] for r in rows if "skipped" in r)),
           "S1_readable": s1, "ordinary_readable": share([(r["patient"], r["state"] != "unreadable") for r in usual]), "S2_ordinary": s2,
           "S3_seizures": s3, "S4_ratio": s4,
           "met": {"S1": s1["share"] >= .8, "S2": s2["share"] <= .1, "S3": s3["share"] >= .5, "S4": s4["ratio"] >= 5 and s4["ci95"][0] >= 3},
           "by_kind": by("kind"), "by_vigilance": by("vigilance"), "patients_with_a_rise": [sum(any(v) for v in most.values()), len(most)]}
    Path(argv[1]).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("by_kind",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
