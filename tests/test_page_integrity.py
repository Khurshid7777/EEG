"""The two teaching pages as they are sent: the script is readable for a browser and the file is not older than its sources (increment 215)."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = {"nerve_path.html": "build_nerve_page.py", "brain_film.html": "build_film_page.py"}
PARSE = "const fs=require('fs'),vm=require('vm');for(const s of JSON.parse(fs.readFileSync(0)))new vm.Script(s)"


def parses(html: str) -> subprocess.CompletedProcess:
    import json

    scripts = [s for a, s in re.findall(r"<script([^>]*)>(.*?)</script>", html, re.S) if "json" not in a]
    assert scripts
    return subprocess.run(["node", "-e", PARSE], input=json.dumps(scripts), capture_output=True, text=True)


@pytest.mark.skipif(not shutil.which("node"), reason="node reads the script of the page")
@pytest.mark.parametrize("page", PAGES)
def test_a_browser_can_read_the_script(page):
    html = (ROOT / "docs" / page).read_text(encoding="utf-8")
    r = parses(html)
    assert r.returncode == 0, r.stderr[-600:]
    twice = html.replace("</script></body>", "const D=1;const D=2;</script></body>").replace("</script>\n</body>", "const D=1;const D=2;</script>\n</body>")
    assert twice != html and parses(twice).returncode != 0, "a name declared twice must be noticed"


@pytest.mark.parametrize("page", PAGES)
def test_the_page_is_built_from_the_present_sources(page, tmp_path):
    out = tmp_path / page
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / PAGES[page]), str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-600:]
    assert out.read_bytes() == (ROOT / "docs" / page).read_bytes(), f"rebuild: python scripts/{PAGES[page]} docs/{page}"


def test_every_block_has_one_id():
    for page in PAGES:
        html = re.sub(r"<script.*?</script>", "", (ROOT / "docs" / page).read_text(encoding="utf-8"), flags=re.S)
        ids = re.findall(r'\bid="([^"]+)"', html)
        assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1]
