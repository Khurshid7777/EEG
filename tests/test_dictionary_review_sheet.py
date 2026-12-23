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
