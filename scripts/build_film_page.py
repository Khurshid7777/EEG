"""python scripts/build_film_page.py docs/brain_film.html — one offline file: the brain, four open examples, the reader of the user's own EDF."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(out: str) -> None:
    m = json.loads((ROOT / "src/neurolens/outputs/brain_mesh.json").read_text())
    data = {**json.loads((ROOT / "scripts/film_clips.json").read_text(encoding="utf-8")), "mesh": {k: m[k] for k in ("p", "f", "s", "electrodes")}}
    page = (ROOT / "scripts/film_page.html").read_text(encoding="utf-8")
    page = page.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    page = page.replace("/*FILM*/", (ROOT / "scripts/film.js").read_text(encoding="utf-8").split("if(typeof module")[0]).replace("/*UI*/", (ROOT / "scripts/film_ui.js").read_text(encoding="utf-8"))
    Path(out).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
