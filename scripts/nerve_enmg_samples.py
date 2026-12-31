"""Cut 1.5 s from each of the three needle recordings of PhysioNet emgdb 1.0.0 (Open Data Commons Attribution License v1.0).

    python -I scripts/nerve_enmg_samples.py DIR_WITH_DAT scripts/nerve_enmg_samples.json
The window is the one whose strength is closest to the median of the active part of the recording: chosen by rule, not by eye."""
import base64
import json
import sys
from pathlib import Path

import numpy as np

FS, SEC = 4000, 1.5


def cut(f: Path) -> dict:
    x = np.fromfile(f, "<i2").astype(float) / 10.0                           # microvolts: 10000 units per millivolt
    n = int(FS * SEC)
    starts = np.arange(0, len(x) - n, FS // 4)
    rms = np.array([np.std(x[i:i + n]) for i in starts])
    active = rms > 0.5 * np.percentile(rms, 90)
    i = int(starts[active][np.argmin(np.abs(rms[active] - np.median(rms[active])))])
    w = x[i:i + n] - np.median(x[i:i + n])
    return {"at_s": i / FS, "fs": FS, "uv": base64.b64encode(np.clip(np.round(w), -32000, 32000).astype("<i2").tobytes()).decode()}


if __name__ == "__main__":
    d = Path(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps({k: cut(d / f"emg_{f}.dat") for k, f in (("ok", "healthy"), ("neuro", "neuropathy"), ("myo", "myopathy"))}) + "\n")
