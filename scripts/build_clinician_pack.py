"""Build the single PDF pack for a clinician reviewer (docs/clinician_pack.pdf).

Contents: cover note, docs/clinician_review_pack.md, docs/interpretation_criteria_summary.md, then the printed comparison page
(docs/demo/compare_demo.html).  Needs Chrome/Chromium (headless print) and poppler's ``pdfunite``; no Python dependencies.

    python scripts/build_clinician_pack.py [OUT.pdf]
"""
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "docs/clinician_review_pack.md", ROOT / "docs/interpretation_criteria_summary.md"]
COMPARE = ROOT / "docs/demo/compare_demo.html"

CSS = """
@page{size:A4;margin:16mm 15mm}
body{font:10.5px/1.4 "DejaVu Sans",Arial,sans-serif;color:#111}
h1{font-size:17px;margin:0 0 8px}h2{font-size:14px;margin:16px 0 6px}h3{font-size:12px;margin:12px 0 4px}
p{margin:5px 0}ul,ol{margin:5px 0 5px 18px;padding:0}li{margin:2px 0}
code{font:10px "DejaVu Sans Mono",monospace;background:#f2f2f2;padding:0 2px}
table{border-collapse:collapse;margin:8px 0;width:100%;break-inside:avoid}
td,th{border:1px solid #888;padding:2px 4px;vertical-align:top;font-size:9.5px}h1,h2,h3{break-after:avoid}p,li{orphans:2;widows:2}th{background:#eee}
.doc{break-before:page}.cover{padding-top:60mm}.cover h1{font-size:22px}.note{border-left:3px solid #c90;padding:4px 8px;margin:10px 0}
"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", s)


def md_to_html(md: str) -> str:
    out, lines, i = [], md.splitlines(), 0
    lst = None
    def close():
        nonlocal lst
        if lst:
            out.append(f"</{lst}>")
            lst = None
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            close()
            head = [c.strip() for c in ln.strip().strip("|").split("|")]
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>")
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
                i += 1
            out.append("</table>")
            continue
        m = re.match(r"^(#{1,3})\s+(.*)", ln)
        if m:
            close()
            out.append(f"<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>")
        elif re.match(r"^\s*[-*]\s+", ln) or re.match(r"^\s*\d+\.\s+", ln):
            kind = "ol" if re.match(r"^\s*\d+\.", ln) else "ul"
            if lst != kind:
                close()
                out.append(f"<{kind}>")
                lst = kind
            out.append("<li>" + inline(re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", ln)) + "</li>")
        elif ln.strip().startswith(">"):
            close()
            out.append(f'<div class="note">{inline(ln.strip().lstrip("> "))}</div>')
        elif ln.strip():
            close()
            out.append(f"<p>{inline(ln)}</p>")
        else:
            close()
        i += 1
    close()
    return "\n".join(out)


def chrome() -> str:
    for c in ("google-chrome", "chromium", "chromium-browser", "/opt/pw-browsers/chromium"):
        p = shutil.which(c) or (c if Path(c).is_file() else None)
        if p:
            return p
    sys.exit("Chrome/Chromium not found")


def to_pdf(src: Path, dst: Path) -> None:
    subprocess.run([chrome(), "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={dst}",
                    src.as_uri()], check=True, capture_output=True, timeout=120)


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/clinician_pack.pdf"
    cover = ('<div class="cover"><h1>NeuroLens — пакет для клинической оценки / Klinik baholash paketi</h1>'
             "<p>Справочные строки страницы сравнения двух записей ЭЭГ: черновик, ожидает клинической оценки формулировок.</p>"
             '<div class="note">Справочный материал, не диагноз. Система — поддержка решения; заключение остаётся за врачом. '
             "Пороги зафиксированы заранее на открытых данных здоровых людей; клинических данных пока нет.</div>"
             "<p>Состав: (1) что нужно оценить и вопросы; (2) сводка проверенных критериев — что введено и что отклонено; "
             "(3) печатная форма страницы сравнения (образец).</p></div>")
    body = "".join(f'<div class="doc">{md_to_html(p.read_text(encoding="utf-8"))}</div>' for p in SOURCES)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "pack.html").write_text(f'<!doctype html><meta charset="utf-8"><style>{CSS}</style>{cover}{body}', encoding="utf-8")
        to_pdf(td / "pack.html", td / "pack.pdf")
        to_pdf(COMPARE, td / "compare.pdf")
        subprocess.run(["pdfunite", str(td / "pack.pdf"), str(td / "compare.pdf"), str(out)], check=True)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
