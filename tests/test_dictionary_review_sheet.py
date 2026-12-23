import subprocess
import sys
from pathlib import Path

from neurolens.outputs.case_dictionary import load_dictionary

ROOT = Path(__file__).resolve().parents[1]


def test_review_sheet_holds_every_text(tmp_path):
    import docx

    out = tmp_path / "s.docx"
    subprocess.run([sys.executable, str(ROOT / "scripts/dictionary_review_sheet.py"), str(out)], check=True)
    d = docx.Document(str(out))
    text = "\n".join(c.text for t in d.tables for r in t.rows for c in r.cells)
    for code, e in load_dictionary()["entries"].items():
        for field in ("title", "plain", "not_means", "ask_neurologist", "term", "principle"):
            assert e[field]["ru"] in text and e[field]["uz"] in text, (code, field)


def test_review_sheet_holds_the_zone_texts(tmp_path):
    import docx

    from neurolens.outputs.case_dictionary import load_zones

    out = tmp_path / "s.docx"
    subprocess.run([sys.executable, str(ROOT / "scripts/dictionary_review_sheet.py"), str(out)], check=True)
    text = "\n".join(c.text for t in docx.Document(str(out)).tables for r in t.rows for c in r.cells)
    for z in load_zones()["zones"].values():
        assert all(z[f][lang] in text for f in ("name", "does") for lang in ("ru", "uz"))


def test_review_sheet_holds_centres_and_bedside_checks(tmp_path):
    import docx

    from neurolens.outputs.case_dictionary import load_bedside, load_centers

    out = tmp_path / "s.docx"
    subprocess.run([sys.executable, str(ROOT / "scripts/dictionary_review_sheet.py"), str(out)], check=True)
    text = "\n".join(c.text for t in docx.Document(str(out)).tables for r in t.rows for c in r.cells)
    texts = [c[f] for c in load_centers()["centers"].values() for f in ("name", "does", "note") if c[f]]
    texts += [c["evidence"]["result"] for c in load_centers()["centers"].values() if c["evidence"]]
    texts += [t[f] for t in load_bedside()["tests"] for f in ("name", "do", "normal")]
    for x in texts:
        assert x["ru"].replace("{opp}", "правой") in text and x["uz"].replace("{opp}", "o‘ng") in text, x


def test_both_sheets_hold_the_burst_suppression_caveats(tmp_path):
    import docx

    from neurolens.layer5_reasoning.rules_engine import CAVEATS

    assert set(CAVEATS) == {"reversible", "unknown"}
    for lang in ("uz", "en"):
        out = tmp_path / f"{lang}.docx"
        subprocess.run([sys.executable, str(ROOT / "scripts/dictionary_review_sheet.py"), "--lang", lang, str(out)], check=True)
        cells = [c.text for t in docx.Document(str(out)).tables for r in t.rows for c in r.cells]
        for x in CAVEATS.values():
            assert x["ru"] in cells and x[lang] in cells, (lang, x["ru"])
