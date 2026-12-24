"""Increment 158: the check on the Kaggle HMS data and its notebook, on a folder in the same layout."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

import assess_periodic_hms as hms  # noqa: E402
import kaggle_hms_notebook as kaggle  # noqa: E402

COLUMNS = "Fp1 F3 C3 P3 F7 T3 T5 O1 Fz Cz Pz Fp2 F4 C4 P4 F8 T4 T6 O2 EKG".split()
OURS = [p for p in range(1, 40) if hms.part_of(p) == hms.PART]


def eeg(seconds, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * 200)
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=(20, n)), axis=1) / np.maximum(np.fft.rfftfreq(n, 1 / 200), 1) ** .8, n, axis=1)
    return pd.DataFrame((x * 12 / x.std(1, keepdims=True)).T.astype(np.float32), columns=COLUMNS)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("hms") / "input" / "competitions" / "x"
    (d / "train_eegs").mkdir(parents=True)
    rows, votes = [], lambda **k: {f"{v}_vote": k.get(v, 0) for v in hms.VOTES}
    for i in range(12):
        x = eeg(50 if i < 8 else 90, i)
        if i == 2:
            x.iloc[:, 4] = np.nan
        x.to_parquet(d / "train_eegs" / f"{100 + i}.parquet")
        for sub, t in enumerate((0.0,) if i < 8 else (0.0, 40.0)):
            v = votes(lpd=11 + sub, other=1) if i % 2 else votes(other=12 + sub)
            rows.append({"eeg_id": 100 + i, "eeg_sub_id": sub, "eeg_label_offset_seconds": t, "patient_id": OURS[i // 2], **v})
    rows.append({"eeg_id": 999, "eeg_sub_id": 0, "eeg_label_offset_seconds": 0.0, "patient_id": next(p for p in range(1, 40) if hms.part_of(p) != hms.PART), **votes(other=12)})
    pd.DataFrame(rows).to_csv(d / "train.csv", index=False)
    return d


def test_one_window_per_recording_of_this_part(folder):
    w = {r["eeg"]: r for r in hms.windows(folder)}
    assert sorted(w) == list(range(100, 112))                                    # the closed patients never appear
    assert w[100]["t"] == 0 and w[109]["t"] == 40 and sum(w[109]["votes"]) == 13   # the window with the most votes


def test_groups_and_the_labelled_ten_seconds():
    r = lambda t=0., **k: {"patient": 1, "t": t, "votes": [k.get(v, 0) for v in hms.VOTES]}  # noqa: E731
    rows = [r(lpd=8, gpd=2, other=2), r(lpd=7, other=5), r(other=12), r(gpd=3), r(lpd=1, other=9)]
    g = hms.groups(rows)
    assert (g["pd"], g["no_pd"], g["pd_few_votes"]) == ([rows[0]], [rows[2], rows[4]], [rows[3]])
    assert hms.meets(r(40.), (30, 61)) and not hms.meets(r(40.), (30, 60)) and not hms.meets(r(40.), (70, 90))
    assert hms.meets(r(40.), (70, 90), whole=True)


def test_auc_and_share():
    assert hms.auc([3, 2], [1, 0]) == 1 and hms.auc([1, 1], [1, 1]) == .5
    s = hms.share([{"patient": i % 5, "k": i % 2} for i in range(20)], lambda r: r["k"])
    assert s[0] == .5 and s[3:] == [10, 20, 5]


def test_totals_of_known_recordings(tmp_path):
    def row(i, patient, kind, score=None, at=(18, 40), raw=None, **more):
        ev = lambda s, a=at: [] if s is None else [[*a, 1.0, s, "left"]]  # noqa: E731
        ch = lambda s: [e[:4] for e in ev(s)]  # noqa: E731
        return {"eeg": i, "patient": patient, "t": 0.0, "votes": [0, 12, 0, 0, 0, 0] if kind == "pd" else [0, 0, 0, 0, 0, 12], "seconds": 50.0, "empty": 0.0,
                "level": 9.0, "beat": "eeg", "chains": ch(score), "events": ev(score), "raw_chains": ch(raw or score), "raw_events": ev(raw or score), "old": [], **more}

    bad = lambda i, kind, **k: {**{q: v for q, v in row(i, i, kind).items() if q in ("eeg", "patient", "t", "votes")}, **k}  # noqa: E731
    rows = [row(1, 1, "pd", 5.0), row(2, 2, "pd", 3.5), row(3, 3, "pd", raw=6.0), row(4, 4, "pd", 5.0, at=(35, 48)), row(5, 5, "no"), row(6, 6, "no", 3.4),
            row(7, 7, "no"), row(8, 8, "no", old=[[10, 25, True]]), bad(9, "pd", error="ValueError: x"), bad(10, "no", seconds=50.0, empty=1.0, unreadable=True)]
    (tmp_path / "hms_details.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = hms.summary(tmp_path)
    p, q = s["groups"]["pd"], s["groups"]["no_pd"]
    k = lambda v: v[3:5]  # noqa: E731
    assert (k(p["red"]), k(p["any"]), k(p["any_in_50_s"]), k(p["raw_red"])) == ([1, 5], [2, 5], [3, 5], [2, 5])     # an error counts as not found
    assert (k(q["red"]), k(q["any"]), k(q["old_any"])) == ([0, 4], [1, 4], [1, 4])                                 # an unreadable one is left out
    assert s["errors"] == 1 and s["error_kinds"] == {"ValueError: x": 1} and s["unreadable"]["pd"] == s["unreadable"]["no_pd"] == 1
    assert s["decision"] == {"K1_any": False, "K2_red": False, "K3_false_any": False, "K4_false_red": True, "K5_better_than_old": True}
    assert s["side"]["lpd"]["left"] == 2 and s["auc_raw"][0] > s["auc"][0]


def test_an_empty_channel_is_unreadable_and_a_missing_one_an_error(folder, tmp_path):
    w = next(r for r in hms.windows(folder) if r["eeg"] == 102)
    assert hms.analyse((w, folder / "train_eegs"))["unreadable"]
    eeg(50).drop(columns="Cz").to_parquet(tmp_path / "102.parquet")
    assert "no channels ['CZ']" in hms.analyse((w, tmp_path))["error"]


def test_the_notebook_runs_from_its_own_archive(folder, tmp_path, monkeypatch, capsys):
    nb, out = kaggle.notebook(), tmp_path / "out"
    assert json.dumps(nb) == json.dumps(kaggle.notebook())
    monkeypatch.setenv("HMS_IN", str(folder.parents[1]))
    monkeypatch.setenv("HMS_OUT", str(out))
    monkeypatch.setenv("HMS_CODE", str(tmp_path / "code"))
    ns = {}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            exec(compile(c["source"], c["id"], "exec"), ns)  # noqa: S102
    text = capsys.readouterr().out
    assert "ВСЁ В ПОРЯДКЕ" in text and "ГОТОВО" in text
    s = json.loads((out / "hms_summary.json").read_text())
    assert s["archive"] == hashlib.sha256(kaggle.archive()).hexdigest() and s["recordings"] == 12 and s["errors"] == 0 and s["unreadable"]["no_pd"] == 1
    assert s["groups"]["lpd"]["any"][4] == 6 and s["groups"]["no_pd"]["any"][4] == 5      # noise only: nothing to find


def test_the_notebook_carries_nothing_private():
    import io
    import zipfile

    z = zipfile.ZipFile(io.BytesIO(kaggle.archive()))
    text = "\n".join(z.read(n).decode("utf-8") for n in z.namelist()).lower() + kaggle.INTRO.lower()
    for word in ("@gmail", "khurshid", "kgat_", "/home/user", "session_0"):
        assert word not in text, word
    assert not [n for n in z.namelist() if n.startswith("data/")]
