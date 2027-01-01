"""Four short pieces of open recordings for the film of activity (increment 210).

    python scripts/film_clips.py scripts/film_clips.json
19 electrodes, average reference, 0.5-45 Hz, 200 samples a second, microvolts x 5 in 16 bits. The pieces were chosen because they
are clear to look at; they prove nothing about how often such pictures occur."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
ALIAS = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
FS, PAD = 200, 3.0


def pack(x, fs, name, say, source, url, view, mode, speed):
    """x: 19 x samples in microvolts with PAD seconds on both sides."""
    x = sosfiltfilt(butter(2, (.5, 45), "bandpass", fs=fs, output="sos"), x - x.mean(1, keepdims=True))
    x = resample_poly(x, FS, int(fs), axis=1)[:, int(PAD * FS):-int(PAD * FS)]
    x = x - x.mean(0)
    return {"name": name, "say": say, "source": source, "url": url, "view": view, "mode": mode, "speed": speed, "fs": FS, "n": x.shape[1],
            "uv5": base64.b64encode(np.clip(np.round(x * 5), -32767, 32767).astype("<i2").tobytes()).decode()}


def edf(path, start, seconds, scale=1.0):
    import mne

    r = mne.io.read_raw_edf(path, verbose="ERROR")
    fs, names = r.info["sfreq"], {}
    for n in r.ch_names:
        k = n.upper().replace("EEG", "").strip()
        for c in CH + list(ALIAS):
            if k == c.upper():
                names.setdefault(ALIAS.get(c, c), n)
    a = int((start - PAD) * fs)
    return r.get_data(picks=[names[c] for c in CH], start=a, stop=a + int((seconds + 2 * PAD) * fs)) * 1e6 * scale, fs


def spike():
    """The marked discharge of vepiset that stands out most over one temple."""
    best = None
    for f in sorted((ROOT / "data/vepiset/small").glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        fs, ch = float(z["fs"]), [str(c) for c in z["ch"]]
        idx = [ch.index(c) for c in CH]
        x = z["x"][idx].astype(float) * float(z["scale"])
        x = sosfiltfilt(butter(2, (1, 40), "bandpass", fs=fs, output="sos"), x)
        x -= x.mean(0)
        for t, _ in z["dis"]:
            i = int(t * fs)
            if i < 9 * fs or i > x.shape[1] - 9 * fs:
                continue
            w, back = np.abs(x[:, i - int(.25 * fs):i + int(.25 * fs)]).max(1), x[:, i - int(6 * fs):i + int(6 * fs)].std(1)
            k = int((w / back).argmax())
            if CH[k] in ("T3", "T4", "F7", "F8", "T5", "T6") and back.max() < 30:
                score = (w / back)[k] * w[k] / np.sort(w)[-6]
                if best is None or score > best[0]:
                    best = (score, f, i, fs, idx, float(z["scale"]), CH[k])
    _, f, i, fs, idx, scale, where = best
    x = np.load(f)["x"][idx][:, i - int((4 + PAD) * fs):i + int((4 + PAD) * fs)].astype(float) * scale
    return x, fs, where, f.stem


def alpha(c):
    """The healthy person whose ten seconds from the first minute hold the largest share of 8-12 Hz at the back of the head."""
    best = None
    for r in c.records():
        try:
            x, fs = edf(c.fetch(r), 60, 10, 1e-6)           # the unit is written there in a way MNE does not know: these are microvolts
        except ValueError:                                   # a wrong clock in the header of some files
            continue
        y = sosfiltfilt(butter(2, (1, 40), "bandpass", fs=fs, output="sos"), x - x.mean(0))
        if np.abs(y).max() > 120:
            continue
        f = np.fft.rfftfreq(y.shape[1], 1 / fs)
        p = (np.abs(np.fft.rfft(y[-2:])) ** 2).sum(0)
        share = p[(f >= 8) & (f < 12)].sum() / p[(f >= 1) & (f < 30)].sum()
        if best is None or share > best[0]:
            best = (share, x, fs)
    return best[1:]


def main(out):
    import mne

    mne.set_log_level("ERROR")
    sys.path.insert(0, str(ROOT / "src"))
    from neurolens.datasets.ds004504 import Ds003775Client

    a, fa = alpha(Ds003775Client())
    b, fb, where, who = spike()
    s, fs = edf(ROOT / "data/physionet/siena/PN10/PN10-7.8.9.edf", 12920, 20)
    ids = json.loads((ROOT / "docs/increment152_ids.json").read_text())["record_ids"]
    m, fm = edf(next((ROOT / "data/nmt").rglob(f"{ids[243]:07d}.edf")), 486, 8, 100.0)
    clips = {
        "alpha": pack(a, fa, "Покой, глаза закрыты", "Здоровый человек. Сзади то сильнее, то слабее идёт ритм около 10 волн в секунду. Выберите «Альфа» и посмотрите, где он сильнее.", "OpenNeuro ds003775, CC0", "https://openneuro.org/datasets/ds003775", "back", "alpha", 1),
        "spike": pack(b, fb, "Разряд", f"Разряд отметили врачи, которые собирали эти записи, примерно на 4-й секунде, громче всего у {where}. Замедлите показ и посмотрите, где он начинается и куда переходит.", "vepiset, Lin и соавторы, 2025, CC BY", "https://doi.org/10.6084/m9.figshare.28069568", "left" if where in ("T3", "F7", "T5") else "right", "volt", .05),
        "seizure": pack(s, fs, "Приступ", "Приступ отметили врачи, которые собирали эти записи, с 3-й секунды. Волны сразу видны с двух сторон. Выберите «Дельта» или «Тета», чтобы увидеть силу, а не отдельные волны.", "Siena Scalp EEG, PN10, CC BY 4.0", "https://physionet.org/content/siena-scalp-eeg/1.0.0/", "front", "theta", 1),
        "blink": pack(m, fm, "Моргание: это не мозг", "Человек моргает. Лоб вспыхивает ярче, чем при многих болезнях, но это движение глаз, а не работа мозга. Фильм помеху от мозга не отличает: смотрите на кривую.", "NMT, Khan и соавторы, 2022, CC BY 4.0", "https://doi.org/10.5281/zenodo.10909103", "front", "volt", .2)}
    Path(out).write_text(json.dumps({"channels": CH, "clips": clips}, ensure_ascii=False) + "\n", encoding="utf-8")
    print(who, where, {k: v["n"] for k, v in clips.items()})


if __name__ == "__main__":
    main(sys.argv[1])
