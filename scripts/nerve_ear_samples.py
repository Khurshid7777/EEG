"""Mean auditory brainstem response of healthy listeners at four loudness levels, from PhysioNet earndb 1.0.0 (Open Data Commons
Attribution License v1.0; Silva and Epstein, J Acoust Soc Am 2010). 4 kHz tone bursts, not clicks: they show the shape and how
the peaks come later as the sound fades, and are not compared with the norms for clicks.

    python -I scripts/nerve_ear_samples.py DIR_WITH_AVERAGES scripts/nerve_ear_samples.json
Every listener who has both repetitions at that level; each weighs the same; band 100-2000 Hz, as is usual for this response;
no choice by eye."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

LEVELS, FS, MS = (100, 80, 60, 40), 48000, 14          # below 40 dB only two people were recorded


def read(d: Path, n: int, level: int, r: int):
    h = d / f"N{n}_evoked_ave{level}_F4_R{r}.hea"
    if not h.exists():
        return None
    g = float(re.search(r"ave\S+\.dat 32 (\S+?)/(\w+) .*ABR", h.read_text()).group(1))
    return np.fromfile(h.with_suffix(".dat"), "<i4").reshape(-1, 2)[:, 0] / g          # physical unit of the header


def main(d: Path, out: Path) -> None:
    k, sos, curves, people = int(FS * MS / 1000), butter(2, (100, 2000), "bandpass", fs=FS, output="sos"), {}, {}
    for l in LEVELS:
        x = [[read(d, n, l, r) for r in (1, 2)] for n in range(1, 9)]
        x = [np.mean([sosfiltfilt(sos, v - v.mean()) for v in p], axis=0)[:k] for p in x if all(v is not None for v in p)]
        m = np.mean(x, axis=0)
        curves[str(l)], people[str(l)] = [round(float(v / np.abs(m).max()), 3) for v in m[::4]], len(x)
    out.write_text(json.dumps({"listeners": people, "step_ms": 4000 / FS, "curves": curves}) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
