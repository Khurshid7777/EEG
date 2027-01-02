"""Increment 209: the folder for the physicians holds what they need and none of our answers."""
import re
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
docx = pytest.importorskip("docx")
import build_doctor_pack as pack  # noqa: E402
import nerve_doctor_sheet3 as sheet3  # noqa: E402
import nerve_doctor_sheet4 as sheet4  # noqa: E402


@pytest.fixture(scope="module")
def z(tmp_path_factory):
    d = tmp_path_factory.mktemp("pack")
    extra = {}
    for n in pack.EXTRA:
        extra[n] = d / n
        extra[n].write_bytes(b"x")
    pack.build(d / "p.zip", extra)
    return zipfile.ZipFile(d / "p.zip")


def words(z, name):
    with z.open(name) as f:
        d = docx.Document(f)
        return "\n".join([p.text for p in d.paragraphs] + [c.text for t in d.tables for r in t.rows for c in r.cells])


def test_no_report_and_no_answer_gets_in(z):
    names = z.namelist()
    assert names and not any(re.search(r"increment|report|decision|prereg|\.py$|\.json$|\.md$", n, re.I) for n in names), names
    for n in names:
        if n.endswith(".docx"):
            t = words(z, n)
            if "sheet3" in n:                       # the words of the page stand there on purpose, after the cases
                with z.open(n) as f:
                    body = ["".join(x.text or "" for x in e.iter() if x.tag.endswith("}t")) for e in docx.Document(f).element.body]
                t = " ".join(body[:next(i for i, x in enumerate(body) if x.startswith("Часть 3"))])
            assert not any(c["answer"] in t for c in [*sheet3.CASES, *sheet4.EARS]), n


def test_everything_a_letter_promises_lies_next_to_it(z):
    for folder, _, files in pack.FOLDERS:
        have = {Path(n).name for n in z.namelist() if n.startswith(folder + "/")}
        assert have >= {Path(f).name for f in files}
        letter = next(n for n in z.namelist() if n.startswith(folder + "/") and "Письмо" in n)
        t = words(z, letter)
        for m in re.findall(r"[\w/]+\.(?:docx|html|png)", t.split("Вложени")[-1] if "Вложени" in t else ""):
            assert Path(m).name in have, (folder, m)


def test_the_page_is_kept_apart_until_the_sheet_is_filled(z):
    pages = [n for n in z.namelist() if n.endswith("nerve_path.html")]
    assert len(pages) == 6 and all("Открыть после листа" in n for n in pages)


def test_the_guide_names_every_folder_and_what_not_to_send(z):
    t = words(z, "НАЧНИТЕ ЗДЕСЬ.docx")
    assert all(f in t for f, _, _ in pack.FOLDERS) and "Не отправляйте" in t and "increment197" in t and "increment202" in t and "increment213" in t and "increment231" in t and "increment241" in t and "increment243" in t


def test_letters_keep_their_tables_and_places_to_fill(z):
    n = next(n for n in z.namelist() if n.startswith("4") and "Письмо" in n)
    with z.open(n) as f:
        assert len(docx.Document(f).tables) == 2
    assert "**" not in "".join(words(z, n) for n in z.namelist() if "Письмо" in n)


def test_the_example_pdf_goes_with_the_texts_to_check(z):
    """Increment 239: the physician who checks the texts also judges the first sheet of the PDF."""
    assert "5 Врачу, который проверит тексты/uchebnyy_protokol.pdf" in z.namelist()
    t = words(z, "5 Врачу, который проверит тексты/Письмо.docx")
    assert "uchebnyy_protokol.pdf" in t and "первый лист" in t.lower()
