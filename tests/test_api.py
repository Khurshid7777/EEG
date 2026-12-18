"""REST API tests (TZ §12, §14) via FastAPI TestClient."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from neurolens.api.app import create_app
from neurolens.api.deid import deidentify_result, hash_identifier
from neurolens.feedback.log import FeedbackLogger


KEY = "test-key-123"


@pytest.fixture()
def client_and_paths(configs, tmp_path, demo_edf):
    audit = tmp_path / "audit.jsonl"
    fb = tmp_path / "feedback.jsonl"
    app = create_app(config=configs, audit_path=audit, feedback_path=fb, api_keys=[KEY],
                     data_root=demo_edf.parent)
    return TestClient(app, headers={"X-API-Key": KEY}), audit, fb


def test_health_and_version(client_and_paths):
    client, _, _ = client_and_paths
    assert client.get("/health").json()["status"] == "ok"
    v = client.get("/version").json()
    assert v["neurolens_version"]
    assert v["rule_base_version"]
    assert "event" in v["schemas"]


def test_montages(client_and_paths):
    client, _, _ = client_and_paths
    names = {m["name"] for m in client.get("/config/montages").json()}
    assert {"double_banana", "referential", "transverse"} <= names


def test_analyze_path_deidentified(client_and_paths, demo_edf):
    client, audit, _ = client_and_paths
    r = client.post("/analyze", json={"path": str(demo_edf), "provider": "deterministic", "age_years": 55})
    assert r.status_code == 200
    j = r.json()
    assert len(j["events"]) > 0
    # deidentified: source filename scrubbed, subject hash present
    assert j["recording"]["provenance"]["source_file"] is None
    assert j["subject_id"] and len(j["subject_id"]) == 16
    assert audit.exists()


def test_analyze_missing_file(client_and_paths):
    client, _, _ = client_and_paths
    assert client.post("/analyze", json={"path": "/no/such.edf"}).status_code == 403   # outside the root
    assert client.post("/analyze", json={"path": "no_such.edf"}).status_code == 404     # inside, missing


def test_analyze_upload(client_and_paths, demo_edf):
    client, _, _ = client_and_paths
    with open(demo_edf, "rb") as fh:
        r = client.post(
            "/analyze/upload",
            files={"file": ("rec.edf", fh, "application/octet-stream")},
            data={"provider": "deterministic", "mode": "A"},
        )
    assert r.status_code == 200
    assert len(r.json()["events"]) > 0
    prior = r.json()["record_summary"]
    with open(demo_edf, "rb") as fh:
        r2 = client.post("/analyze/upload", files={"file": ("rec.edf", fh, "application/octet-stream")},
                         data={"provider": "deterministic", "prior_record_summary": json.dumps(prior)})
    sc = r2.json()["serial_comparison"]
    assert not sc["any_exceeds"] and all(q["change"] in (0.0, None) for q in sc["quantities"])
    assert "прошлой записью" in sc["text"]["ru"]
    with open(demo_edf, "rb") as fh:
        bad = client.post("/analyze/upload", files={"file": ("rec.edf", fh)}, data={"prior_record_summary": "[1]"})
    assert bad.status_code == 422


def test_monitor(client_and_paths, demo_edf):
    client, _, _ = client_and_paths
    r = client.post("/monitor", json={"path": str(demo_edf)})
    assert r.status_code == 200
    j = r.json()
    assert "alarms" in j and j["n_windows"] > 0
    assert j["seizure_burden"] is not None
    # source deidentified to the subject hash
    assert j["source"] == j["subject_id"]


def test_feedback_recorded(client_and_paths):
    client, _, fb = client_and_paths
    r = client.post("/feedback", json={
        "recording_id": "rec1", "target_kind": "event",
        "target_ref": "diffuse_slowing", "action": "confirm",
    })
    assert r.status_code == 200
    records = FeedbackLogger(fb).read_all()
    assert len(records) == 1 and records[0].target_ref == "diffuse_slowing"


def test_schema_endpoint(client_and_paths):
    client, _, _ = client_and_paths
    assert client.get("/schemas/event").json()["title"] == "Event"
    assert client.get("/schemas/does_not_exist").status_code == 404


def test_audit_log_written(client_and_paths, demo_edf):
    client, audit, _ = client_and_paths
    client.post("/analyze", json={"path": str(demo_edf), "provider": "deterministic"})
    lines = audit.read_text(encoding="utf-8").splitlines()
    assert lines
    import json
    entry = json.loads(lines[-1])
    assert entry["endpoint"] == "/analyze" and entry["subject_id"]
    assert entry["neurolens_version"]


def test_deid_unit():
    result = {"recording": {"provenance": {"source_file": "patient_john.edf"}}}
    out, sid = deidentify_result(result)
    assert out["recording"]["provenance"]["source_file"] is None
    assert out["subject_id"] == sid == hash_identifier("patient_john.edf")
    # original untouched (deep copy)
    assert result["recording"]["provenance"]["source_file"] == "patient_john.edf"


def test_monitor_and_upload_accept_neonatal_age(client_and_paths, demo_edf, monkeypatch):
    import neurolens.realtime.monitor as mon_mod

    seen = []
    real_init = mon_mod.RealtimeMonitor.__init__

    def spy(self, *a, patient=None, **k):
        seen.append(patient)
        real_init(self, *a, patient=patient, **k)

    monkeypatch.setattr(mon_mod.RealtimeMonitor, "__init__", spy)
    client, _, _ = client_and_paths
    r = client.post("/monitor", json={"path": str(demo_edf), "window_s": 10, "step_s": 5,
                                      "postmenstrual_age_weeks": 40})
    assert r.status_code == 200 and seen[-1].postmenstrual_age_weeks == 40
    with open(demo_edf, "rb") as fh:
        r = client.post("/analyze/upload", files={"file": ("x.edf", fh)},
                        data={"provider": "deterministic", "postmenstrual_age_weeks": "40"})
    assert r.status_code == 200


def test_monitor_request_overrides_do_not_leak(client_and_paths, demo_edf, configs):
    """Regression: per-request window/step must not mutate the server's shared config."""
    before = (configs.realtime.window_s, configs.realtime.step_s)
    client, _, _ = client_and_paths
    r = client.post("/monitor", json={"path": str(demo_edf), "window_s": 10, "step_s": 5})
    assert r.status_code == 200
    assert (configs.realtime.window_s, configs.realtime.step_s) == before


def test_check_upload(client_and_paths, demo_edf):
    client, audit, _ = client_and_paths
    with open(demo_edf, "rb") as fh:
        r = client.post("/check/upload", files={"file": ("demo.edf", fh)}, data={"age_years": "40"})
    assert r.status_code == 200
    body = r.json()
    names = {c["name"]: c["status"] for c in body["checks"]}
    assert names["format"] == "ok" and names["patient_age"] == "ok" and body["path"] == "demo.edf"
    assert "/check/upload" in audit.read_text()


def _bv_zip(names=("r",)):
    import io
    import zipfile

    import numpy as np

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n in names:
            x = (np.random.default_rng(0).normal(0, 200, (19, 250 * 240))).astype("<i2")
            z.writestr(f"deep/../{n}.eeg", x.T.tobytes())
            chans = "".join(f"Ch{i + 1}={c},,0.1\n" for i, c in enumerate(
                ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz",
                 "P4", "T6", "O1", "O2"]))
            z.writestr(f"{n}.vhdr", "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\n"
                       f"DataFile={n}.eeg\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
                       "NumberOfChannels=19\nSamplingInterval=4000\n[Binary Infos]\nBinaryFormat=INT_16\n"
                       "[Channel Infos]\n" + chans)
    return buf.getvalue()


def test_check_upload_zip_brainvision(client_and_paths):
    client, _, _ = client_and_paths
    r = client.post("/check/upload", files={"file": ("rec.zip", _bv_zip())}, data={"age_years": "30"})
    assert r.status_code == 200
    st = {c["name"]: c["status"] for c in r.json()["checks"]}
    assert st["format"] == "ok" and st["electrodes_1020"] == "ok" and st["sampling_rate"] == "ok"
    r = client.post("/check/upload", files={"file": ("two.zip", _bv_zip(("a", "b")))})
    assert r.status_code == 422 and "one per request" in r.json()["detail"]
    r = client.post("/check/upload", files={"file": ("bad.zip", b"not a zip")})
    assert r.status_code == 422


def test_security_auth_paths_and_limits(configs, tmp_path, demo_edf):
    """D86: API key required, path endpoints confined to the data root, upload size capped."""
    app = create_app(config=configs, audit_path=tmp_path / "a.jsonl", feedback_path=tmp_path / "f.jsonl",
                     api_keys=[KEY], data_root=demo_edf.parent, max_upload_bytes=1024)
    anon = TestClient(app)
    assert anon.get("/health").status_code == 200                       # liveness stays open
    assert anon.get("/version").status_code == 401
    assert anon.post("/analyze", json={"path": str(demo_edf)}).status_code == 401
    assert TestClient(app, headers={"X-API-Key": "wrong"}).get("/version").status_code == 401
    c = TestClient(app, headers={"X-API-Key": KEY})
    assert c.get("/version").status_code == 200
    assert c.post("/analyze", json={"path": "../../etc/passwd"}).status_code == 403
    assert c.get("/schemas/..%2F..%2Fsecret").status_code == 404
    with open(demo_edf, "rb") as fh:                                      # far above 1 KB
        assert c.post("/check/upload", files={"file": ("x.edf", fh)}).status_code == 413
    # no keys configured: refused, unless explicitly allowed (local use)
    nokeys = create_app(config=configs, audit_path=tmp_path / "b.jsonl", api_keys=[])
    assert TestClient(nokeys).get("/version").status_code == 401
    local = create_app(config=configs, audit_path=tmp_path / "c.jsonl", api_keys=[], allow_no_auth=True)
    assert TestClient(local).get("/version").status_code == 200
    # without a data root the path endpoints are off
    noroot = create_app(config=configs, audit_path=tmp_path / "d.jsonl", api_keys=[KEY])
    assert TestClient(noroot, headers={"X-API-Key": KEY}).post(
        "/analyze", json={"path": str(demo_edf)}).status_code == 403



def test_analyze_upload_digitized_edf_runs_with_flag(client_and_paths, tmp_path):
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from neurolens.layer1_ingest import paper_digitize as pdz

    client, _, _ = client_and_paths
    d = pdz.Digitized(np.random.default_rng(0).standard_normal((3, 1800)) * 20, 180.0, ["Fp1", "Fp2", "F3"], 6.0, 0.0)
    edf = pdz.save_edf(d, tmp_path / "dig.edf")
    with open(edf, "rb") as fh:
        r = client.post("/analyze/upload", files={"file": ("rec.edf", fh, "application/octet-stream")},
                        data={"provider": "deterministic", "mode": "A"})
    assert r.status_code == 200 and "digitized_from_image" in str(r.json())
