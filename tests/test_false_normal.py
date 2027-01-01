"""Increment 218: no single spoiled value may leave «в норме» on the page (docs/increment218_protocol.md)."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hunt_false_normal as h  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")


def test_healthy_people_are_still_called_normal():
    """Otherwise the hunt would be empty."""
    r = h.read([{"enmg": h.enmg.HEALTHY}, {"ear": h.ear.HEALTHY}, {"veg": h.auto.HEALTHY}, {"enmg": {**h.enmg.HEALTHY, "needle.deltoid|L": "ok", "rns.hand": 3}}])
    assert all(x["says"] and x["calm"] for x in r)


def test_no_spoiled_value_is_called_normal():
    n, bad = h.hunt()
    assert n > 15000 and not bad, (n, len(bad), bad[:12])


def test_no_conclusion_for_a_child_even_on_the_sheet():
    r = h.read([{"enmg": {**h.enmg.HEALTHY, "age": 15}}, {"ear": {**h.ear.HEALTHY, "age": 15}}])
    assert not any(x["says"] or x["calm"] for x in r)


def test_a_lone_number_says_what_is_missing():
    import json
    import subprocess

    js = "const N=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.v.map(v=>N.enmgRead(d.N,d.E,v,'preston').notes.join(' '))))"
    H = h.enmg.HEALTHY
    v = [{k: x for k, x in H.items() if k != "ulnar.cv|L"}, H, {**H, "tibial.ampp|R": 3}, {**H, "needle.biceps|L": "fasc"}]
    p = subprocess.run(["node", "-e", js, str(h.HERE / "nerve_enmg.js")], input=json.dumps({"N": h.enmg.data(), "E": h.exam_data(), "v": v}), capture_output=True, text=True, check=True)
    lone, full, tibial, fasc = json.loads(p.stdout)
    assert "не с чем сравнить" in lone and "локтевой" in lone and "не с чем" not in full and "большеберцов" in tibial.lower() and "Подёргивания" in fasc
