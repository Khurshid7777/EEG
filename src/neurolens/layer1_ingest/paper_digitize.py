"""Digitise an image of an EEG page (paper strip photo / screenshot) into numeric channels (increment 135).

Classical, dependency-light pipeline (numpy, scipy, Pillow) — no learned models, no super-resolution (it invents detail):
  luminance -> multi-level Otsu (dark trace vs. coloured grid vs. paper) -> deskew (row-profile search) -> equal horizontal channel
  bands -> per-column candidates -> Viterbi tracing -> calibration (mm/s, uV/mm, pixels/mm) -> uniform series at ``px_per_mm * speed`` Hz.

The result is for VIEWING only.  All thresholds and indices of the project were fitted on digital recordings; filtering, amplitude
accuracy and frequency detail of a picture are not those of a digital record, so no quantitative markers should be computed from it.
Assumptions (documented limits): the image is cropped to the plotting area, channels are equally spaced top to bottom, the trace is
darker than the grid and the paper, scale (mm/s, uV/mm) and channel names are supplied by the user.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from .edf_lock import one_edf_at_a_time

VIEW_ONLY_NOTE = ("Оцифровано с изображения: только для просмотра, количественные пометки и заключение не вычисляются. / "
                  "Tasvirdan raqamlashtirilgan: faqat ko'rish uchun.")


@dataclass
class Digitized:
    data_uv: np.ndarray            # (n_channels, n_samples)
    fs: float                      # samples per second (= px_per_mm * speed)
    names: list[str]
    px_per_mm: float
    skew_deg: float
    warnings: list[str] = field(default_factory=list)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _hist(gray: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(np.clip(gray, 0, 255), bins=256, range=(0, 256))
    return h.astype(float) / max(1, h.sum())


def otsu2(gray: np.ndarray) -> float:
    p = _hist(gray)
    w = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    mt = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (mt * w - m) ** 2 / (w * (1 - w))
    return float(np.nanargmax(s))


def otsu3(gray: np.ndarray) -> tuple[float, float]:
    """Two thresholds (3 classes) maximising between-class variance (256-bin histogram)."""
    p = _hist(gray)
    i = np.arange(256)
    w = np.cumsum(p)
    m = np.cumsum(p * i)
    mt = m[-1]
    best, bt = -1.0, (85, 170)
    for t1 in range(1, 254):
        w0, m0 = w[t1], m[t1]
        if w0 <= 0:
            continue
        w1 = w[t1 + 1:] - w0                      # classes (t1, t2]
        m1 = m[t1 + 1:] - m0
        w2 = 1 - w[t1 + 1:]
        m2 = mt - m[t1 + 1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            v = m0 * m0 / w0 + np.where(w1 > 0, m1 * m1 / w1, 0) + np.where(w2 > 0, m2 * m2 / w2, 0)
        k = int(np.argmax(v))
        if v[k] > best:
            best, bt = v[k], (t1, t1 + 1 + k)
    return float(bt[0]), float(bt[1])


def trace_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of the darkest class (the curve); falls back to 2-class Otsu if the 3-class mask is implausible."""
    g = _luminance(rgb)
    t1, _ = otsu3(g)
    m = g <= t1
    frac = float(m.mean())
    if not 0.0005 <= frac <= 0.15:
        m = g <= otsu2(g)
    return m


def estimate_skew(mask: np.ndarray, max_deg: float = 5.0, step: float = 0.25) -> float:
    """Angle (degrees, scipy.ndimage.rotate convention) that makes the baselines most horizontal (max row-profile variance)."""
    small = mask[::2, ::2].astype(float)
    best, ba = -1.0, 0.0
    for a in np.arange(-max_deg, max_deg + 1e-9, step):
        r = ndimage.rotate(small, a, reshape=False, order=1, mode="constant", cval=0.0)
        v = float(np.var(r.sum(axis=1)))
        if v > best:
            best, ba = v, float(a)
    return ba


def _rotate_rgb(rgb: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 1e-9:
        return rgb
    paper = np.median(rgb.reshape(-1, 3), axis=0)
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = ndimage.rotate(rgb[..., c], angle, reshape=False, order=1, mode="constant", cval=float(paper[c]))
    return out


def estimate_px_per_mm(rgb: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """Pixels per millimetre from the periodicity of a 1 mm grid (column profile of the green channel); None if no clear peak."""
    g = rgb[..., 1].astype(float).copy()
    if mask is not None:
        g[ndimage.binary_dilation(mask, iterations=2)] = np.median(g)
    prof = g.mean(axis=0)
    prof = prof - ndimage.uniform_filter1d(prof, 61)
    n = len(prof)
    if n < 64:
        return None
    sp = np.abs(np.fft.rfft(prof * np.hanning(n)))
    fr = np.fft.rfftfreq(n)                       # cycles / pixel; a 1 mm grid -> 1 / px_per_mm
    sel = (fr >= 0.05) & (fr <= 0.5)
    if not sel.any():
        return None
    k = np.flatnonzero(sel)[int(np.argmax(sp[sel]))]
    if sp[k] < 4 * np.median(sp[1:]) or k < 1 or k >= len(sp) - 1:
        return None
    while True:                                    # thin grid lines are rich in harmonics: descend to the fundamental
        h = k // 2
        lo = max(1, h - 2)
        win = sp[lo:h + 3]
        if h < 1 or fr[h] < 0.05 or len(win) == 0 or win.max() < 0.4 * sp[k]:
            break
        k = lo + int(np.argmax(win))
    a, b, c = np.log(sp[k - 1] + 1e-12), np.log(sp[k] + 1e-12), np.log(sp[k + 1] + 1e-12)
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    f = (k + d) / (n)                              # cycles / pixel (rfftfreq step is 1/n)
    return float(1.0 / f) if f > 0 else None


def _trace_band(m: np.ndarray, r0: int, r1: int, centre: float, k: int = 8, lam: float = 1.0, mu: float = 0.05) -> np.ndarray:
    """Viterbi trace through column candidates (centres of dark runs) in rows [r0, r1); NaN where a column has no candidate."""
    sub = m[r0:r1]
    h, w = sub.shape
    cand: list[np.ndarray] = []
    for x in range(w):
        col = sub[:, x]
        d = np.diff(np.concatenate(([0], col.view(np.uint8), [0])))
        st = np.flatnonzero(d == 1)
        en = np.flatnonzero(d == -1)
        if len(st) == 0:
            cand.append(np.empty(0))
            continue
        c = (st + en - 1) / 2.0 + r0
        if len(c) > k:                              # keep the candidates closest to the band centre
            c = c[np.argsort(np.abs(c - centre))[:k]]
        cand.append(c)
    xs = [x for x in range(w) if len(cand[x])]
    out = np.full(w, np.nan)
    if not xs:
        return out
    un = [mu * np.abs(cand[x] - centre) for x in xs]
    cost = un[0].copy()
    back: list[np.ndarray] = []
    for j in range(1, len(xs)):
        prev, cur = cand[xs[j - 1]], cand[xs[j]]
        tr = cost[:, None] + lam * np.abs(prev[:, None] - cur[None, :])
        arg = np.argmin(tr, axis=0)
        cost = tr[arg, np.arange(len(cur))] + un[j]
        back.append(arg)
    idx = int(np.argmin(cost))
    path = [idx]
    for arg in reversed(back):
        idx = int(arg[idx])
        path.append(idx)
    path.reverse()
    for j, x in enumerate(xs):
        out[x] = cand[x][path[j]]
    ok = ~np.isnan(out)
    if ok.sum() >= 2:
        out = np.interp(np.arange(w), np.flatnonzero(ok), out[ok])
    return out


def digitize_array(rgb: np.ndarray, n_channels: int, speed_mm_s: float, uv_per_mm: float, px_per_mm: float | None = None,
                   names: list[str] | None = None, deskew: bool = True) -> Digitized:
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    rgb = rgb[..., :3]
    warns: list[str] = [VIEW_ONLY_NOTE]
    mask = trace_mask(rgb)
    angle = estimate_skew(mask) if deskew else 0.0
    if abs(angle) > 1e-9:
        rgb = _rotate_rgb(rgb, angle)
        mask = trace_mask(rgb)
    if px_per_mm is None:
        px_per_mm = estimate_px_per_mm(rgb, mask)
        if px_per_mm is None:
            raise ValueError("масштаб пикселей/мм не определён по сетке; задайте px_per_mm / px/mm ni kiriting")
        warns.append(f"px/мм оценено по сетке: {px_per_mm:.2f}")
    h, w = mask.shape
    spacing = h / n_channels
    rows = []
    for i in range(n_channels):
        centre = (i + 0.5) * spacing
        r0, r1 = int(max(0, centre - 0.9 * spacing)), int(min(h, centre + 0.9 * spacing))
        y = _trace_band(mask, r0, r1, centre)
        if np.isnan(y).all():
            warns.append(f"канал {i + 1}: кривая не найдена")
            y = np.full(w, centre)
        rows.append(-(y - np.nanmedian(y)) / px_per_mm * uv_per_mm)
    nm = list(names) if names else [f"Ch{i + 1}" for i in range(n_channels)]
    if len(nm) != n_channels:
        raise ValueError("число имён каналов не совпадает с числом каналов")
    return Digitized(np.vstack(rows), float(px_per_mm * speed_mm_s), nm, float(px_per_mm), float(angle), warns)


def digitize_image(path: str | Path, n_channels: int, speed_mm_s: float = 30.0, uv_per_mm: float = 7.0,
                   px_per_mm: float | None = None, names: list[str] | None = None, deskew: bool = True) -> Digitized:
    from PIL import Image

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=float)
    return digitize_array(rgb, n_channels, speed_mm_s, uv_per_mm, px_per_mm, names, deskew)


@one_edf_at_a_time
def save_edf(d: Digitized, path: str | Path) -> Path:
    import pyedflib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wr = pyedflib.EdfWriter(str(path), len(d.names), file_type=pyedflib.FILETYPE_EDFPLUS)
    try:
        wr.setEquipment("digitized-from-image (view only)")
        wr.setSignalHeaders([{"label": n, "dimension": "uV", "sample_frequency": d.fs, "physical_max": 2000.0,
                              "physical_min": -2000.0, "digital_max": 32767, "digital_min": -32768, "transducer": "",
                              "prefilter": "digitized"} for n in d.names])
        wr.writeSamples([np.clip(x, -1999, 1999) for x in d.data_uv])
        wr.writeAnnotation(0, -1, "DIGITIZED FROM IMAGE - VIEW ONLY")
    finally:
        wr.close()
    return path
