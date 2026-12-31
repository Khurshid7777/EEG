"""Increment 197: the second sheet: spinal cord, map of numbness, seizure. The doctor answers first; the page must do what the sheet says."""
import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import nerve_cord as cord  # noqa: E402
import nerve_doctor_sheet2 as sheet  # noqa: E402
import nerve_vessels as ves  # noqa: E402
from test_nerve_cord import ALL, ask  # noqa: E402
from test_nerve_vessels import mesh, said  # noqa: E402, F401


def png(path):
    c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(b"\0" * 14)) + c(b"IEND", b""))


@pytest.fixture()
def text(tmp_path):
    from docx import Document

    for n in sheet.pictures():
        png(tmp_path / f"{n}.png")
    sheet.build(tmp_path / "a.docx", tmp_path)
    d = Document(str(tmp_path / "a.docx"))
    return d, [p.text for p in d.paragraphs], [[c.text for c in r.cells] for t in d.tables for r in t.rows]


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
def test_the_page_says_what_the_cases_of_the_cord_describe():
    span = lambda s: [] if not s else ALL[ALL.index(s[0]):ALL.index(s[1]) + 1]  # noqa: E731
    out = ask(*(dict(preset=c["preset"], side=c.get("side", "L"), level=c["level"], n=c["n"]) for c in sheet.CORD_CASES))
    for c, r in zip(sheet.CORD_CASES, out):
        for h in "LR":
            assert r["pain"][h] == span(c["pain"][h]) and r["vib"][h] == span(c["vib"][h]), c["story"]
        assert {k.split("|")[1] for k in r["power"]} == set(c["weak"]), c["story"]
        assert set(c["signs"]) <= set(r["signs"]), c["story"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
def test_the_page_says_what_the_cases_of_the_arteries_describe(said):  # noqa: F811
    for c in sheet.ARTERY_CASES:
        r = said[c["artery"] + c["side"]]
        assert {k: r[k] for k in c["gives"]} == c["gives"] and r["urgent"], c["story"]


def test_the_answers_are_not_given_away(text):
    d, words, rows = text
    first = [r for r in rows if r[0].startswith(("К", "Н", "А"))]
    assert len(first) == len(sheet.CORD_CASES) + len(sheet.SKIN_CASES) + len(sheet.ARTERY_CASES) and all(c == "" for r in first for c in r[2:])
    before = " ".join(words[:next(i for i, w in enumerate(words) if w.startswith("Часть 4"))] + [c for r in first for c in r])
    for p in cord.PRESETS.values():
        assert p["name"] not in before
    for a in ves.ARTERIES.values():
        assert a["name"] not in before and a["clue"] not in before
    for name, _ in sheet.SKIN_CASES:
        assert name not in " ".join(words + [c for r in rows for c in r])
    assert not any(w in before.lower() for w in ("броун", "сирингом", "конус"))


def test_every_pattern_of_the_page_is_there_to_be_checked(text):
    _, _, rows = text
    flat = " ".join(c for r in rows for c in r)
    for p in cord.PRESETS.values():
        assert p["name"] in flat and p["clue"] in flat and p["why"] in flat
    for a in ves.ARTERIES.values():
        assert a["name"] in flat and a["clue"] in flat and a["eeg"] in flat
    assert [r[-1] for r in rows if r[0].startswith(("Б", "М", "Э"))].count("") == len(ves.ARTERIES) + len(cord.PRESETS) + len(sheet.SEIZURE)


def test_the_sheet_fits_the_page_it_describes(text):
    page = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    data = json.JSONDecoder().raw_decode(page, page.index("{", page.index("D=")))[0]
    assert "Спинной мозг" in page and data["cord"]["presets"] == json.loads(json.dumps(cord.PRESETS)) and data["vessels"]["arteries"] == json.loads(json.dumps(ves.ARTERIES))
    _, words, _ = text
    assert any("врач" in w for w in words) and not any("леч" in w and "не использу" not in w for w in words)


def test_the_first_sheet_is_left_as_it_was():
    """It may already lie on a doctor's table: its numbers must stay."""
    said = subprocess.run(["git", "log", "-1", "--format=%s", "--", "docs/nerve_doctor_sheet_ru.docx"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "197" not in said
