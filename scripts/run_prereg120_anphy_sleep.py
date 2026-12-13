"""Increment 120 (pre-registered: docs/preregistration_increment120.md): delta target statistic on ANPHY-Sleep (OSF r26fh), within-night contrasts.

    PYTHONPATH=src:scripts python scripts/run_prereg120_anphy_sleep.py list OUT.json                 # file ids of the per-subject zips (metadata only)
    PYTHONPATH=src:scripts python scripts/run_prereg120_anphy_sleep.py run IDS.json OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_prereg120_anphy_sleep.py assess OUT.jsonl OUT.json

The zip holds a deflated EDF (EDF+D, 1 kHz, 94 channels) and a scoring text; the EDF can only be read sequentially, so the stream is
inflated on the fly and cut off right after the last needed record.
"""
import json
import re
import struct
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg119_delta_target as r119  # noqa: E402

DELTA, ZSTAR, K = r119.DELTA, r119.ZSTAR, r119.K
EPOCH_S, BLOCK_S, FS_TARGET = 30, 60.0, 500
SETTLE_S = 60            # the first minute of the record is not used for the wake block
MAX_T_S = 9000           # nothing later than 150 min from the start is read
GAP_N2_S = 600           # second N2 block (control) starts >= 10 min after the first
EXCLUDE = re.compile(r"^(SO\d|ZY\d|ECG\d?|EOG\d?|CHEMG\d|RLEG|LLEG|EDF ANNOTATIONS)", re.I)
MIDLINE = {"FZ": "Fz", "CZ": "Cz", "PZ": "Pz"}   # the pipeline matches standard names case-sensitively
LABELS = {"W": "W", "N1": "N1", "N2": "N2", "N3": "N3", "R": "R"}


# ----------------------------------------------------------------------------------- scoring and block selection (pure)
def parse_scoring(text):
    """'label<TAB>onset_s<TAB>duration_s' lines -> {epoch_start_s (multiple of 30): label}. Labels outside W/N1/N2/N3/R are ignored."""
    ep = {}
    for ln in text.replace("\r", "\n").split("\n"):
        m = re.match(r"^\s*([A-Za-z0-9]+)\s+(-?\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*$", ln)
        if not m or m.group(1) not in LABELS:
            continue
        t0, dur = float(m.group(2)), float(m.group(3))
        k0 = int(round(t0 / EPOCH_S))
        for k in range(k0, k0 + int(round(dur / EPOCH_S))):
            ep[k * EPOCH_S] = m.group(1)
    return ep


def blocks_of(ep, label, t_min=0, t_max=MAX_T_S):
    """Starts (s) of 60-s blocks: two consecutive 30-s epochs, both exactly ``label``; the block ends no later than t_max."""
    return [t for t in sorted(ep) if t >= t_min and t + BLOCK_S <= t_max and ep[t] == label and ep.get(t + EPOCH_S) == label]


def pick_blocks(ep):
    """-> dict with the blocks used for one participant (or {'why': ...}).
    W: earliest W block starting >= SETTLE_S that ends before the first N1/N2/N3 epoch after it (pre-sleep wake);
    N2a: earliest N2 block after W; N3: earliest N3 block after W; N2b: earliest N2 block starting >= GAP_N2_S after N2a (control)."""
    w = [t for t in blocks_of(ep, "W", SETTLE_S)]
    if not w:
        return {"why": "no wake block"}
    tw = None
    for t in w:
        first_sleep = min([s for s, l in ep.items() if s >= t + BLOCK_S and l in ("N1", "N2", "N3")] or [10 ** 9])
        if t + BLOCK_S <= first_sleep:
            tw = t
            break
    if tw is None:
        return {"why": "no wake block before sleep onset"}
    n2 = blocks_of(ep, "N2", tw + BLOCK_S)
    n3 = blocks_of(ep, "N3", tw + BLOCK_S)
    out = {"W": tw, "N2a": n2[0] if n2 else None, "N3": n3[0] if n3 else None, "N2b": None}
    if n2:
        later = [t for t in n2 if t >= n2[0] + GAP_N2_S]
        out["N2b"] = later[0] if later else None
    return out


# ----------------------------------------------------------------------------------- zip / EDF streaming
def _local(path, rng, stream):
    """file:// support for tests (curl cannot take a suffix range on files)."""
    size = Path(path).stat().st_size
    a, b = 0, size - 1
    if rng:
        s0, s1 = rng.split("-")
        a, b = (max(0, size - int(s1)), size - 1) if s0 == "" else (int(s0), int(s1) if s1 else size - 1)
    if stream:
        return subprocess.Popen(["tail", "-c", f"+{a + 1}", path], stdout=subprocess.PIPE)
    with open(path, "rb") as f:
        f.seek(a)
        return f.read(b - a + 1)


def _curl(url, rng=None, stream=False):
    if url.startswith("file://"):
        return _local(url[7:], rng, stream)
    cmd = ["curl", "-sSfL", "--retry", "5", "--retry-delay", "4"] + (["-r", rng] if rng else []) + [url]
    if stream:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE)
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def zip_entries(url, tail=1 << 20):
    """Central directory read from the tail of the zip -> [{name, method, csize, usize, lho}] (zip64 sizes/offsets handled)."""
    d = _curl(url, rng=f"-{tail}")
    i = d.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no end of central directory")
    _, _, _, _, n_ent, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", d[i:i + 22])
    j = i - cd_size
    out = []
    for _ in range(n_ent):
        (_, _, _, _, meth, _, _, _, csz, usz, nl, el, cl, _, _, _, lho) = struct.unpack("<IHHHHHHIIIHHHHHII", d[j:j + 46])
        name = d[j + 46:j + 46 + nl].decode("utf-8", "replace")
        ex = d[j + 46 + nl:j + 46 + nl + el]
        k = 0
        while k + 4 <= len(ex):
            tag, sz = struct.unpack("<HH", ex[k:k + 4])
            if tag == 1:
                vals = list(struct.unpack("<" + "Q" * (sz // 8), ex[k + 4:k + 4 + sz]))
                if usz == 0xFFFFFFFF and vals:
                    usz = vals.pop(0)
                if csz == 0xFFFFFFFF and vals:
                    csz = vals.pop(0)
                if lho == 0xFFFFFFFF and vals:
                    lho = vals.pop(0)
            k += 4 + sz
        out.append({"name": name, "method": meth, "csize": csz, "usize": usz, "lho": lho})
        j += 46 + nl + el + cl
    return out


def data_offset(url, lho):
    h = _curl(url, rng=f"{lho}-{lho + 29}")
    nl, el = struct.unpack("<HH", h[26:30])
    return lho + 30 + nl + el


def read_small(url, ent):
    raw = _curl(url, rng=f"{data_offset(url, ent['lho'])}-{data_offset(url, ent['lho']) + ent['csize'] - 1}")
    return (zlib.decompress(raw, -15) if ent["method"] == 8 else raw).decode("utf-8", "replace")


def edf_header(h):
    ns = int(h[252:256])
    H = h[256:256 + 256 * ns]
    f = lambda off, w: [H[off + i * w: off + (i + 1) * w].decode("latin-1").strip() for i in range(ns)]  # noqa: E731
    labels = f(0, 16)
    o = 16 * ns + 80 * ns + 8 * ns
    pmin, pmax, dmin, dmax = (np.array([float(v) for v in f(o + 8 * ns * q, 8)]) for q in range(4))
    nsamp = [int(v) for v in f(o + 8 * ns * 4 + 80 * ns, 8)]
    return {"ns": ns, "labels": labels, "pmin": pmin, "pmax": pmax, "dmin": dmin, "dmax": dmax, "nsamp": nsamp,
            "hdr_bytes": int(h[184:192]), "n_rec": int(h[236:244]), "rec_dur": float(h[244:252]), "start": h[168:184].decode("latin-1")}


def stream_records(url, entry, want_recs):
    """Sequentially inflate the EDF in ``entry`` and return (header, {record_index: bytes}) for the records in ``want_recs``;
    the transfer is cut off after the last wanted record."""
    want, last = set(want_recs), max(want_recs)
    off = data_offset(url, entry["lho"])
    p = _curl(url, rng=f"{off}-", stream=True)
    z = zlib.decompressobj(-15) if entry["method"] == 8 else None
    buf, o, hdr, rs, r, got = bytearray(), 0, None, None, 0, {}
    try:
        while True:
            chunk = p.stdout.read(1 << 20)
            if not chunk:
                break
            buf += z.decompress(chunk) if z else chunk
            if hdr is None and len(buf) >= 256:
                ns = int(bytes(buf[252:256]))
                if len(buf) >= 256 + 256 * ns:
                    hdr = edf_header(bytes(buf[:256 + 256 * ns]))
                    rs = 2 * sum(hdr["nsamp"])
                    o = hdr["hdr_bytes"]
            while hdr is not None and len(buf) - o >= rs:
                if r in want:
                    got[r] = bytes(buf[o:o + rs])
                o += rs
                r += 1
                if r > last:
                    return hdr, got
            if hdr is not None and o > (8 << 20):
                del buf[:o]
                o = 0
    finally:
        p.kill()
        p.wait()
    return hdr, got


def decode_block(hdr, recs, idx):
    """-> (names, x[ch, samples] in uV at fs_in, fs_in, tal_ok) for EEG channels of the consecutive records ``idx``."""
    ns, nsamp = hdr["ns"], hdr["nsamp"]
    edge = np.concatenate([[0], np.cumsum(nsamp)])
    ann = [i for i, l in enumerate(hdr["labels"]) if l.lower().startswith("edf annotations")]
    keep = [i for i, l in enumerate(hdr["labels"]) if not EXCLUDE.match(l) and i not in ann and nsamp[i] == nsamp[0]]
    fs = nsamp[keep[0]] / hdr["rec_dur"]
    parts, tal_ok = [], True
    for r in idx:
        v = np.frombuffer(recs[r], dtype="<i2")
        parts.append(np.stack([v[edge[i]:edge[i + 1]] for i in keep]).astype(np.float64))
        if ann:
            a = bytes(recs[r][2 * edge[ann[0]]:2 * edge[ann[0] + 1]])
            m = re.match(rb"^\+(-?[\d.]+)\x14", a)
            tal_ok = tal_ok and bool(m) and abs(float(m.group(1)) - r * hdr["rec_dur"]) < 0.01
    x = np.concatenate(parts, axis=1)
    sc = (hdr["pmax"] - hdr["pmin"]) / (hdr["dmax"] - hdr["dmin"])
    x = (x - hdr["dmin"][keep, None]) * sc[keep, None] + hdr["pmin"][keep, None]
    return [hdr["labels"][i] for i in keep], x, fs, tal_ok


def series_block(names, x, fs, min_clean=12):
    from scipy.signal import decimate

    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.layer1_ingest.electrodes import detect_electrode_system
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.config_loader import load_configs
    from run_prereg112_retest import series_of
    names = [re.sub(r"-Ref$", "", n) for n in names]   # amendment A1: sub-21/25 label channels "Fp1-Ref"
    names = [MIDLINE.get(n, n) for n in names]
    q = max(1, int(round(fs / FS_TARGET)))
    if q > 1:
        x = decimate(x, q, ftype="fir", zero_phase=True, axis=1)
    sig = UnifiedSignal(signal=x.astype(np.float32), sampling_rate_hz=fs / q, channel_names=names, electrode_system=detect_electrode_system(names),
                        reference="unknown", source="anphy")
    sig = apply_filters(sig, load_configs().filters)
    return series_of(sig, 4.0, t_max=BLOCK_S, min_clean=min_clean)


def one(args):
    from run_prereg118_sedation import _pair
    name, url = args
    sid = int(re.findall(r"\d+", name)[0])
    row = {"sub": sid, "name": name}
    try:
        ents = zip_entries(url)
        edf = next(e for e in ents if e["name"].lower().endswith(".edf"))
        txt = next(e for e in ents if e["name"].lower().endswith(".txt"))
        pick = pick_blocks(parse_scoring(read_small(url, txt)))
        if "why" in pick:
            return {**row, "error": pick["why"]}
        need = {k: v for k, v in pick.items() if v is not None}
        recs = sorted({int(t) + i for t in need.values() for i in range(int(BLOCK_S))})
        hdr, got = stream_records(url, edf, recs)
        ser, tal = {}, {}
        for k, t in need.items():
            idx = [int(t) + i for i in range(int(BLOCK_S))]
            if any(i not in got for i in idx):
                ser[k], tal[k] = (None, {"eligible": False, "why": "record missing"}), False
                continue
            names, x, fs, ok = decode_block(hdr, got, idx)
            tal[k] = ok
            ser[k] = series_block(names, x, fs) if ok else (None, {"eligible": False, "why": "time stamps not contiguous"})
        out = {**row, "blocks": need, "n_rec_header": hdr["n_rec"], "pairs": []}
        for kind, a, b in (("W_N3", "W", "N3"), ("W_N2", "W", "N2a"), ("N2_N2", "N2a", "N2b")):
            if a in ser and b in ser:
                out["pairs"].append(_pair(sid, kind, ser[a], ser[b], 0))
        return out
    except Exception as exc:  # noqa: BLE001
        return {**row, "error": repr(exc)[:150]}


# ----------------------------------------------------------------------------------- metadata: file ids
def list_ids(out_path):
    import urllib.request
    url, ids = "https://api.osf.io/v2/nodes/r26fh/files/osfstorage/?page%5Bsize%5D=100", {}
    while url:
        d = json.load(urllib.request.urlopen(url))
        for it in d["data"]:
            a = it["attributes"]
            if a["kind"] == "file" and a["name"].lower().endswith(".zip"):
                ids[a["name"][:-4]] = {"id": it["id"].split("/")[-1], "size": a.get("size")}
        url = d["links"].get("next")
    Path(out_path).write_text(json.dumps(ids, indent=1))
    return ids


# ----------------------------------------------------------------------------------- assessment (offline)
def assess(rows):
    res = {"zstar": round(ZSTAR, 4), "k": K}
    sd = r119.sd_config()
    flat = [{**p, "sub": r["sub"]} for r in rows for p in r.get("pairs", [])]
    mx = lambda z: float(np.max(np.abs(z)))  # noqa: E731
    up = lambda z: float(np.max(z))  # noqa: E731
    res["A1"] = r115.block(r119.rates(flat, "W_N3", sd, mx, ZSTAR), "sens", 0.80, 0.90, 12)
    res["A2"] = r115.block(r119.rates(flat, "W_N2", sd, mx, ZSTAR), "sens", 0.40, 0.60, 12)
    res["A3"] = r115.block(r119.rates(flat, "N2_N2", sd, mx, ZSTAR), "coverage", 0.85, 0.90, 12)
    desc = {"n_subjects": len(rows), "errors": sorted({str(r.get("error"))[:60] for r in rows if r.get("error")})[:6],
            "n_subjects_with_pairs": sum(1 for r in rows if r.get("pairs"))}
    for kind in ("W_N3", "W_N2", "N2_N2"):
        dd = []
        for p in flat:
            if p["kind"] == kind and p.get("cells"):
                by = {r113.key(c): c["d_log10"] for c in p["cells"]}
                if all(k in by for k in DELTA):
                    dd.append(np.mean([by[k] for k in DELTA]))
        e = {"n_pairs": len(dd),
             "up_only_flag": r115.block(r119.rates(flat, kind, sd, up, ZSTAR), "sens", 0, 0).get("mean"),
             "two_sided_flag": r115.block(r119.rates(flat, kind, sd, mx, ZSTAR), "sens", 0, 0).get("mean")}
        if dd:
            e["delta_mean_d"] = round(float(np.mean(dd)), 3)
            e["frac_delta_up"] = round(float(np.mean(np.array(dd) > 0)), 3)
            e["E_delta"] = round(float(abs(np.mean(dd)) / (np.sqrt(2) * np.sqrt(np.mean([v ** 2 for v in sd.values()])))), 3)
        desc[kind] = e
    desc["unfit_pairs"] = sum(1 for p in flat if not p.get("cells"))
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    res["decision"] = ("sensitivity_and_stability_confirmed" if ok("A1") and ok("A2") and ok("A3") else
                       "sensitivity_confirmed_stability_not" if ok("A1") and ok("A2") else
                       "n3_only" if ok("A1") else "not_confirmed")
    return res


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "list":
        print(json.dumps(list_ids(sys.argv[2]), indent=0)[:600])
    elif mode == "run":
        ids = json.load(open(sys.argv[2]))
        workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        jobs = [(k, f"https://osf.io/download/{v['id']}/") for k, v in sorted(ids.items())]
        with ProcessPoolExecutor(workers) as ex, open(sys.argv[3], "w") as f:
            for row in ex.map(one, jobs):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        res = assess(rows)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
