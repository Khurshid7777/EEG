"""Increment 225: the pages on a phone. Measured in a browser on six cases; here the rules that made it so are kept."""
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src/neurolens/outputs"


def test_the_symptom_table_wraps_instead_of_pushing_the_page_sideways():
    page = (OUT / "regional_view.html").read_text(encoding="utf-8")
    general, own = page.index("td,th{padding"), re.search(r"\.cl td\{[^}]*white-space:normal[^}]*overflow-wrap:break-word", page)
    assert own and own.start() > general
    assert re.search(r"@media \(max-width:600px\)\{\.cl td\{display:block", page), "on a phone the cells stand one under another"


def test_links_and_folded_parts_are_big_enough_for_a_finger():
    for name in ("case_page.html", "regional_view.html"):
        page = (OUT / name).read_text(encoding="utf-8")
        rule = re.search(r"@media \(pointer:coarse\)\{(.*)\}", page)
        assert rule and "min-height:40px" in rule.group(1) and "summary" in rule.group(1), name
