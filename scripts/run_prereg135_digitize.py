"""Increment 135 (pre-registered: docs/preregistration_increment135.md): validation of EEG image digitisation on synthetic pages.

    PYTHONPATH=src:scripts:data/synthetic python scripts/run_prereg135_digitize.py run OUT.json

Pages are drawn here (30 mm/s, 7 uV/mm, 6 px/mm, 22 mm channel pitch, pink 1/5 mm grid, black 2-px line) from the synthetic EDF
generator, in condition A (clean PNG) and B (rotation +-3 deg, blur, noise, JPEG q60, grid colour jitter).
"""
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurolens.layer1_ingest import paper_digitize as pdz  # noqa: E402

CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
SPEED, SENS, PXMM, PITCH_MM, WIN_S = 30.0, 7.0, 6.0, 22.0, 10.0
FS_PX = SPEED * PXMM                                   # 180 samples / s
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
SEG_STARTS = [0, 60, 120, 180, 240, 300]
OFFSETS = [5, 20, 40]
PAPER = (255, 252, 248)


def display_filter(x, fs):
    """Display filter of the pre-registration (amendment A1): zero-phase Butterworth 0.5-70 Hz."""
    sos = signal.butter(2, [0.5, 70.0], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def render_page(sig_uv, fs, grid=(255, 205, 205), grid5=(255, 170, 170)):
    """sig_uv (n_ch, n) at fs, already display-filtered -> RGB uint8 page; returns (image, reference at column times)."""
    n_ch = sig_uv.shape[0]
    w, h = int(WIN_S * FS_PX), int(n_ch * PITCH_MM * PXMM)
    t_col = (np.arange(w) + 0.5) / FS_PX
    t_src = np.arange(sig_uv.shape[1]) / fs
    ref = np.vstack([np.interp(t_col, t_src, s) for s in sig_uv])
    im = Image.new("RGB", (w, h), PAPER)
    dr = ImageDraw.Draw(im)
    for k in range(0, int(w / PXMM) + 1):
        dr.line([(k * PXMM, 0), (k * PXMM, h)], fill=grid5 if k % 5 == 0 else grid, width=1)
    for k in range(0, int(h / PXMM) + 1):
        dr.line([(0, k * PXMM), (w, k * PXMM)], fill=grid5 if k % 5 == 0 else grid, width=1)
    for i in range(n_ch):
        yc = (i + 0.5) * PITCH_MM * PXMM
        pts = [(x + 0.5, yc - ref[i, x] / SENS * PXMM) for x in range(w)]
        dr.line(pts, fill=(0, 0, 0), width=2, joint="curve")
    return im, ref


def degrade(im, seed):
    rng = np.random.default_rng(seed)
    ang = float(rng.uniform(-3, 3))
    im = im.rotate(ang, resample=Image.BILINEAR, fillcolor=PAPER)
    im = im.filter(ImageFilter.GaussianBlur(0.7))
    a = np.asarray(im, dtype=float) + rng.normal(0, 8, (im.height, im.width, 1))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=60)
    buf.seek(0)
    return Image.open(buf).convert("RGB"), ang


def band_power(x, fs):
    f, p = signal.welch(x, fs=fs, nperseg=512)
    return {b: float(np.trapezoid(p[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)])) for b, (lo, hi) in BANDS.items()}


def trace_metrics(rec, ref, fs):
    rec, ref = rec - rec.mean(), ref - ref.mean()
    r = float(np.corrcoef(rec, ref)[0, 1]) if rec.std() > 0 and ref.std() > 0 else 0.0
    sd = abs(rec.std() / ref.std() - 1) if ref.std() > 0 else np.nan
    bp, bq = band_power(rec, fs), band_power(ref, fs)
    db = {b: abs(np.log10(max(bp[b], 1e-12) / max(bq[b], 1e-12))) for b in BANDS}
    return r, float(sd), db


def windows(edf_path):
    import pyedflib

    f = pyedflib.EdfReader(str(edf_path))
    labels = f.getSignalLabels()
    fs = f.getSampleFrequency(labels.index(CH[0]))
    data = np.vstack([f.readSignal(labels.index(c)) for c in CH])
    f.close()
    out = []
    for s in SEG_STARTS:
        for o in OFFSETS:
            a = int((s + o) * fs)
            out.append(data[:, a:a + int(WIN_S * fs)])
    return out, float(fs)


def summarise(vals, key):
    a = np.array([v[key] for v in vals], dtype=float)
    return float(np.nanmedian(a)), float(np.nanpercentile(a, 5)), float(np.nanpercentile(a, 95))


def run(out_json):
    from make_synthetic_edf import make_synthetic_edf

    tmp = Path(tempfile.mkdtemp())
    wins, fs = windows(make_synthetic_edf(tmp / "demo.edf"))
    res = {"A": [], "B": []}
    px_err = []
    for idx, w in enumerate(wins):
        filt = display_filter(w, fs)
        im, ref = render_page(filt, fs)
        for cond, img in (("A", im), ("B", degrade(im, idx)[0])):
            d = pdz.digitize_array(np.asarray(img, dtype=float), len(CH), SPEED, SENS, PXMM, CH)
            for i in range(len(CH)):
                r, sd, db = trace_metrics(d.data_uv[i], ref[i], FS_PX)
                res[cond].append({"r": r, "sd": sd, **{f"db_{b}": v for b, v in db.items()}, "skew": d.skew_deg})
        est = pdz.estimate_px_per_mm(np.asarray(im, dtype=float))
        px_err.append(abs(est / PXMM - 1) if est else np.nan)
    out = {"n_pages": len(wins), "n_traces": len(res["A"]), "px_err_median": float(np.nanmedian(px_err)),
           "px_err_max": float(np.nanmax(px_err)), "px_nan": int(np.isnan(px_err).sum())}
    for c in "AB":
        out[c] = {"r": summarise(res[c], "r"), "sd": summarise(res[c], "sd"),
                  **{f"db_{b}": summarise(res[c], f"db_{b}") for b in BANDS}}
    r_ok = out["A"]["r"][0] >= 0.95 and out["B"]["r"][0] >= 0.90
    sd_ok = out["A"]["sd"][0] <= 0.10 and out["B"]["sd"][0] <= 0.10
    out["M1"], out["M2"] = bool(r_ok), bool(sd_ok)
    out["M3_usable_bands"] = [b for b in BANDS if out["A"][f"db_{b}"][0] <= 0.15 and out["B"][f"db_{b}"][0] <= 0.15]
    out["M4"] = bool(out["px_err_max"] <= 0.02 and out["px_nan"] == 0)
    out["decision"] = "допустим как режим «только просмотр»" if (r_ok and sd_ok) else "не вводится"
    Path(out_json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        print(json.dumps(run(sys.argv[2]), ensure_ascii=False, indent=1))
    else:
        sys.exit(__doc__)
