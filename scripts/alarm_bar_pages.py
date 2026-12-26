"""Pages of the live view for scripts/check_alarm_bar.js (increments 166 and 168): made-up signal, made-up alarms.

    PYTHONPATH=src python scripts/alarm_bar_pages.py <DIR>
"""
import sys
from pathlib import Path

import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.realtime.live import LiveView

FS, NAMES = 128.0, list(STANDARD_1020) + ["ECG"]


def alarm(i, kind, t1, sev):
    return {"id": f"alarm-{i:04d}", "type": kind, "severity": sev, "is_critical_finding": sev == "critical", "t_start": t1 - 30.0, "t_end": float(t1), "confidence": .9,
            "channels": [], "message": {"ru": "", "uz": ""}}


def signal(end, jump):
    """Noise and an ECG of 72 beats per minute; 115 for a minute and a half from `jump` on."""
    rng, t = np.random.default_rng(0), np.arange(int(end * FS)) / FS
    x = 8 * rng.standard_normal((len(NAMES), len(t)))
    at = np.flatnonzero(np.diff(np.floor(np.cumsum(np.where((t > jump) & (t < jump + 90), 115.0, 72.0)) / 60 / FS)) > 0) / FS
    x[-1] = 3 * rng.standard_normal(len(t))
    for b in at:
        k = slice(max(0, int((b - .1) * FS)), int((b + .1) * FS))
        x[-1, k] += 800 * np.exp(-.5 * ((t[k] - b) / .012) ** 2)
    return x


def page(path, end, alarms=(), finished=False, gap=False):
    live = LiveView(min_interval_s=0.0)
    x = signal(end, 900.0)
    cuts = [*range(0, end - 10, 100), end - 10, end]
    for a, b in zip(cuts, cuts[1:]):
        live(x[:, int(a * FS):int(b * FS)], NAMES, FS, float(b) + (3.0 if gap and b == end else 0.0), [q for q in alarms if q["t_end"] <= b])
    live.finished = finished
    path.write_text(live.render(force=True), encoding="utf-8")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    seizure = [alarm(0, "seizure", 930, "critical"), alarm(1, "seizure", 990, "critical")]
    mild = alarm(2, "periodic_discharges", 1080, "warning")
    page(out / "quiet.html", 300)
    page(out / "seizure.html", 1000, seizure)
    page(out / "both.html", 1110, [*seizure, mild])            # a milder alarm came later
    page(out / "mild.html", 1110, [mild])
    page(out / "old.html", 1700, seizure)
    page(out / "over.html", 1000, seizure, finished=True)
    page(out / "gap.html", 300, gap=True)
    page(out / "flat.html", 300, [alarm(3, "seizure", 200, "critical")])                 # a seizure alarm, the heart stays at 72
    page(out / "status.html", 1000, [alarm(4, "status_epilepticus", 990, "critical")])   # the rise was not checked for the status
