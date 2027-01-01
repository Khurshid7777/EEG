"""The count of unnecessary urgent warnings (increment 212)."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from assess_urgent_alarms import count, warnings  # noqa: E402


def test_count_keeps_misses_and_false_alarms_apart():
    c = [{"id": i, "urgent": u} for i, u in enumerate([True, True, False, False, False])]
    assert count(c, [["x"], [], ["x"], [], []]) == {"urgent": 2, "caught": 1, "missed": [1], "routine": 3, "false": [2]}


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
def test_rules_are_really_asked():
    a, b = warnings([{"speech|M": "bad"}, {"foot_up|L": "bad"}])
    assert a and not b
