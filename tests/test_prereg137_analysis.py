"""Pre-registered post-filter logic of increment 137 on synthetic detections (no EEG data)."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg137_analysis as r  # noqa: E402
from neurolens.datasets.annotations import SeizureInterval  # noqa: E402
from neurolens.evaluation.matching import Detection  # noqa: E402


def _rec(file, seizures, hours=1.0):
    return SimpleNamespace(annotation=SimpleNamespace(file=file, seizures=[SeizureInterval(a, b) for a, b in seizures]),
                           duration_s=hours * 3600)


def test_score_auc_and_choose_removes_artifact_alarms():
    recs = [_rec("p1/a.edf", [(1000, 1020)]), _rec("p2/b.edf", [(2000, 2020)])]
    # true alarms have a low CH1; false alarms (electrode artifacts) a high CH1
    dets = {"p1/a.edf": [(Detection(1005, 1030, 0.9), 1.5, 0.1)] + [(Detection(100 * i, 100 * i + 20, 0.8), 6.0, 0.1) for i in range(1, 6)],
            "p2/b.edf": [(Detection(2002, 2030, 0.9), 1.4, 0.1)] + [(Detection(150 * i, 150 * i + 20, 0.8), 7.0, 0.1) for i in range(1, 6)]}
    base = r.score(recs, dets, lambda c, h: True)
    assert base["tp"] == 2 and base["fp"] == 10 and abs(base["fa_h"] - 5.0) < 1e-9
    assert r.auc([6, 7], [1.5, 1.4]) == 1.0
    best, _ = r.choose(recs, dets, ["F1"])
    assert best is not None and best[2]["tp"] == 2 and best[2]["fp"] < base["fp"]
