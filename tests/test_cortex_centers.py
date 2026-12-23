import json
from pathlib import Path

from neurolens.outputs.case_dictionary import load_centers

ROOT = Path(__file__).resolve().parents[1]
TESTED = ("movement", "vision", "hearing")
ALL = {*TESTED, "sensation", "broca", "wernicke", "prefrontal", "spatial"}


def test_status_follows_evidence():
    ev, c = json.loads((ROOT / "docs/center_evidence.json").read_text(encoding="utf-8")), load_centers()["centers"]
    assert set(c) == ALL
    for k in TESTED:
        assert c[k]["status"] == ("confirmed" if ev[k]["passed"] else "not_confirmed"), k
        assert {f: c[k]["evidence"][f] for f in ("n", "k", "share", "ci")} == {f: ev[k][f] for f in ("n", "k", "share", "ci")}
        assert (ROOT / c[k]["evidence"]["report"]).exists() and c[k]["evidence"]["result"]["ru"] and c[k]["evidence"]["result"]["uz"]
    for k in ALL - set(TESTED):
        assert c[k]["status"] == "anatomy_only" and c[k]["evidence"] is None


def test_centres_are_complete_and_unreviewed():
    d = load_centers()
    assert d["reviewed_by_doctor"] is False
    for k, c in d["centers"].items():
        assert c["zones"] and c["gyri"] and set(c["sides"]) <= {"L", "R"}, k
        for f in ("name", "does"):
            assert c[f]["ru"] and c[f]["uz"], (k, f)
        assert c["note"] is None or (c["note"]["ru"] and c["note"]["uz"]), k
