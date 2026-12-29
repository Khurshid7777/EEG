"""Increment 174: files as devices really export them. Read right, or refused with a reason; never silently wrong."""
import sys
from pathlib import Path

import numpy as np
import pytest

from neurolens.layer1_ingest.electrodes import normalize_channel_name
from neurolens.layer1_ingest.file_check import STANDARD_1020, check_recording
from neurolens.layer1_ingest.registry import ingest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
FS, SEC = 200, 240


def eeg(seed=0):
    from scipy.signal import lfilter

    y = lfilter([1], [1, -0.95], np.random.default_rng(seed).normal(0, 1, (19, SEC * FS)), axis=1)
    return y * (20 / y.std())


def write(path, labels, x, dim="uV", scale=1.0, records=None, duration="1", onsets=None, bdf=False):
    """EDF/BDF written byte by byte, so that any header is possible. ``onsets``: record start times of an EDF+D file."""
    n, w = FS, 3 if bdf else 2
    r, top = x.shape[1] // n, 2 ** (8 * w - 1)
    f = lambda s, k: str(s).encode("cp1251")[:k].ljust(k)  # noqa: E731
    k, tal = len(labels) + (onsets is not None), 12
    row = lambda v, last, m: b"".join(f(a, m) for a in v) + (f(last, m) if onsets is not None else b"")  # noqa: E731
    lim = f"{3200 * scale:.6g}"
    note = "BDF Annotations" if bdf else "EDF Annotations"
    h = (b"\xffBIOSEMI" if bdf else f("0", 8)) + f("X X X X", 80) + f("Startdate 01-FEB-2024 X X X", 80) + f("01.02.24", 8) + f("10.00.00", 8) + f(256 * (k + 1), 8)
    h += f(("BDF+D" if bdf else "EDF+D") if onsets is not None else "", 44) + f(r if records is None else records, 8) + f(duration, 8) + f(k, 4)
    h += row(labels, note, 16) + b" " * 80 * k + row([dim] * len(labels), "", 8) + row(["-" + lim] * len(labels), -1, 8) + row([lim] * len(labels), 1, 8)
    h += row([-top] * len(labels), -top, 8) + row([top - 1] * len(labels), top - 1, 8) + b" " * 80 * k + row([n] * len(labels), tal, 8) + b" " * 32 * k
    d = np.clip(np.round((x[:, :r * n] * scale + 3200 * scale) / (6400 * scale) * (2 * top - 1) - top), -top, top - 1).astype("<i4")
    out = [h]
    for i in range(r):
        block = d[:, i * n:(i + 1) * n].reshape(-1, 1).view("u1").reshape(-1, 4)[:, :w]
        out.append(block.tobytes())
        if onsets is not None:
            out.append(f"+{onsets[i]}\x14\x14".encode().ljust(tal * w, b"\0"))
    path.write_bytes(b"".join(out))
    return path


def same(path, x):
    s = ingest(path)
    y = np.stack([s.signal[s.channel_names.index(c)] for c in STANDARD_1020])
    assert np.allclose(y, x[:, :y.shape[1]], atol=0.2)
    return s


@pytest.mark.parametrize("label", ["Fp1-A1A2", "Fp1-A1+A2", "Fp1-AA", "Fp1-Av", "Fp1-N", "Fp1-G2", "Fp1-REF1", "Fp1:A1", "[Fp1]", "1 Fp1", "12:Fp1", "ЭЭГ Fp1-A1",
                                   "EEG Fp1-А1", "ÝÝÃ Fp1-A1"])
def test_labels_of_different_devices(label):
    assert normalize_channel_name(label) == "Fp1"


def test_cyrillic_twins_of_latin_letters_and_russian_ecg():
    assert [normalize_channel_name(c) for c in ("С3", "О1", "Т3", "Р4", "Сz", "ЭКГ", "ЭКГ1", "ЭОГ")] == ["C3", "O1", "T3", "P4", "Cz", "ECG", "ECG1", "EOG"]


def test_other_names_are_left_alone():
    assert [normalize_channel_name(c) for c in ("Fp1-F7", "EEG Fpz-Cz", "Дыхание", "O1", "N", "T7", "A1")][:4] == ["Fp1-F7", "Fpz", "Дыхание", "O1"]
    assert normalize_channel_name("EEG Fpz-Cz", strip_cz=False) == "Fpz-Cz" and normalize_channel_name("A1") == "A1"


@pytest.mark.parametrize("dim,scale", [("мкВ", 1), ("мВ", 1e-3), ("В", 1e-6), ("nV", 1e3), ("нВ", 1e3), ("mV", 1e-3)])
def test_units_in_russian_and_nanovolts(tmp_path, dim, scale):
    x = eeg()
    same(write(tmp_path / "a.edf", [f"ЭЭГ {c}-A1" for c in STANDARD_1020], x, dim=dim, scale=scale), x)


def test_an_unknown_unit_is_named_not_guessed(tmp_path):
    rep = check_recording(write(tmp_path / "a.edf", STANDARD_1020, eeg(), dim="LSB"))
    c = next(c for c in rep.checks if c.name == "amplitude_units")
    assert c.status == "warning" and "LSB" in c.message_ru


def test_a_file_without_data_is_refused(tmp_path):
    rep = check_recording(write(tmp_path / "a.edf", STANDARD_1020, eeg()[:, :0]))
    assert not rep.accepted and "нет данных" in rep.checks[0].message_ru


def test_a_decimal_comma_in_the_record_length(tmp_path):
    x = eeg()
    assert same(write(tmp_path / "a.edf", STANDARD_1020, x, duration="1,0"), x).sampling_rate_hz == FS


@pytest.mark.parametrize("bdf", [False, True])
def test_pauses_of_the_recording_are_said(tmp_path, bdf):
    x = eeg()
    on = [i + (60 if i >= 100 else 0) + (30 if i >= 200 else 0) for i in range(SEC)]
    p = write(tmp_path / ("a.bdf" if bdf else "a.edf"), STANDARD_1020, x, onsets=on, bdf=bdf)
    s = same(p, x)
    assert [(m.onset_s, m.text) for m in s.markers] == [(100.0, "boundary (recording paused 60 s)"), (200.0, "boundary (recording paused 30 s)")]
    c = next(c for c in check_recording(p).checks if c.name == "pauses")
    assert c.status == "warning" and c.value == "2" and "1.5 мин" in c.message_ru


def test_a_recording_without_pauses_has_no_such_warning(tmp_path):
    rep = check_recording(write(tmp_path / "a.edf", STANDARD_1020, eeg(), onsets=list(range(SEC))))
    assert next(c for c in rep.checks if c.name == "pauses").status == "ok"


def test_the_pilot_takes_every_format_the_program_reads(tmp_path):
    from pilot_run import find_records

    for n in ("a.edf", "b.BDF", "c.TRC", "d.lay", "d.dat", "e.vhdr", "e.eeg", "e.vmrk", "f.EEG", "f.21E", "f.LOG", "g.set", "h.txt", "ages.csv"):
        (tmp_path / n).write_text(n)
    assert find_records(tmp_path) == ["a.edf", "b.BDF", "c.TRC", "d.lay", "e.vhdr", "f.EEG", "g.set"]


def test_the_page_says_where_the_pauses_were_and_how_to_find_the_device_time(configs):
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case
    from test_case_model import result

    def said(pauses):
        return [w for w in build_case({**result(), "pauses": pauses}, load_dictionary(), configs.thresholds)["warnings"] if "перерыв" in w["ru"]]

    w = said([{"at_s": 100.0, "gap_s": 60.0}, {"at_s": 4000.0, "gap_s": 3630.0}])
    assert len(w) == 1 and "2" in w[0]["ru"] and "после 1:40 прибавьте 1:00" in w[0]["ru"] and "после 1:06:40 прибавьте 1:01:30" in w[0]["ru"]
    assert "after 1:40 add 1:00" in w[0]["en"] and "1:40" in w[0]["uz"]
    unknown = said([{"at_s": 100.0, "gap_s": None}])[0]["ru"]
    assert "1:40" in unknown and "прибавьте" not in unknown and "не указана" in unknown
    many = said([{"at_s": 60.0 * k, "gap_s": 1.0} for k in range(1, 21)])[0]["ru"]
    assert "и ещё 15" in many and "7:00" not in many
    assert said([]) == [] and not [w for w in build_case(result(), load_dictionary(), configs.thresholds)["warnings"] if "перерыв" in w["ru"]]


def test_pauses_reach_the_result_and_the_protocol(tmp_path):
    from neurolens.contracts.signal import PatientInfo
    from neurolens.layer6_interpret.protocol import render_protocol
    from neurolens.pipeline import Pipeline

    p = write(tmp_path / "a.edf", STANDARD_1020, eeg(), onsets=[i + (60 if i >= 100 else 0) for i in range(SEC)])
    out = Pipeline(provider_pref="deterministic").analyze_signal(ingest(p, patient=PatientInfo(age_years=40)))
    assert out.result_json["pauses"] == [{"at_s": 100.0, "gap_s": 60.0}]
    assert "после 1:40 прибавьте 1:00" in render_protocol(out.report)


def _jumpy():
    """Five joins with a level jump at each, and one sharp wave elsewhere."""
    from neurolens.contracts.signal import Marker, PatientInfo, UnifiedSignal

    x = eeg()
    at = [40.0, 80.0, 120.0, 160.0, 200.0]
    for k, t in enumerate(at):
        x[:, int(t * FS):] += np.linspace(-300, 300, 19)[:, None] * (-1) ** k      # electrodes jump by different amounts
    x[8, 100 * FS:100 * FS + 6] += np.array([60, 160, 220, 160, 60, 20.0])
    return UnifiedSignal(signal=x.astype(np.float32), sampling_rate_hz=FS, channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=40),
                         markers=[Marker(onset_s=t, text="boundary (recording paused)") for t in at]), at


def test_the_jump_where_parts_are_joined_is_no_discharge():
    from neurolens.pipeline import Pipeline

    sig, at = _jumpy()
    pipe = Pipeline(provider_pref="deterministic")
    spikes = lambda s: [e["t_start"] for e in pipe.analyze_signal(s).result_json["events"] if e["code"] == "spike"]  # noqa: E731
    near = lambda ts: [t for t in ts if min(abs(t - a) for a in at) <= 1.0]  # noqa: E731
    assert near(spikes(sig.model_copy(update={"markers": []})))           # without the marks the jumps are taken for discharges
    got = spikes(sig)
    assert not near(got) and any(abs(t - 100.0) < 0.2 for t in got)


def test_joins_do_not_count_as_discharges_that_repeat():
    from neurolens.layer4_detect.ied_ml import away_from_joins

    sig, _ = _jumpy()
    assert away_from_joins(sig, np.array([10.0, 37.0, 39.5, 40.5, 41.5, 60.0])).tolist() == [True, True, False, False, True, True]
    assert away_from_joins(sig.model_copy(update={"markers": []}), np.array([40.0])).all()
