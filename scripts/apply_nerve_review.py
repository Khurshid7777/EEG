"""Bring the answers of a physician (file saved by the page) into the system and build the page again (increment 180).

    python scripts/apply_nerve_review.py otvety_vracha.json [PAGE.html]

"верно" marks the text as checked, a correction is shown on the card as the physician wrote it, a question goes to
docs/nerve_questions.md. An answer about a text that has changed since is not used. The rules of "where to look" are never
changed by a file: a correction of a test is a task for the developer and is listed.
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_nerve_page as page  # noqa: E402

QUESTIONS = page.ROOT / "docs/nerve_questions.md"


def merge(answers: dict, today: str) -> dict:
    if answers.get("kind") != "nerve_review" or not isinstance(answers.get("items"), dict):
        raise SystemExit("это не файл с ответами врача")
    now = page.review_items()
    store = json.loads(page.REVIEW.read_text(encoding="utf-8")) if page.REVIEW.exists() else {}
    out = {"ok": [], "fix": [], "ask": [], "old": [], "empty": []}
    for k, a in answers["items"].items():
        state, text = a.get("state"), " ".join(str(a.get("text") or "").split())[:2000]
        if k not in now or a.get("h") != now[k]["h"]:
            out["old"].append(k)
        elif state not in ("ok", "fix", "ask") or (state != "ok" and not text):
            out["empty"].append(k)
        else:
            out[state].append(k)
            if state == "ask":
                line = f"- [ ] {today} · **{now[k]['name']}** (`{k}`): {text}\n"
                old = QUESTIONS.read_text(encoding="utf-8") if QUESTIONS.exists() else "# Вопросы врача к странице «Нервы и кора»\n\n"
                if f"(`{k}`): {text}\n" not in old:
                    QUESTIONS.write_text(old + line, encoding="utf-8")
            else:
                store[k] = {"h": a["h"], "state": state, "text": text if state == "fix" else "", "date": today}
    page.REVIEW.write_text(json.dumps(store, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    got = merge(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), datetime.date.today().isoformat())
    page.main(Path(sys.argv[2]) if len(sys.argv) > 2 else page.ROOT / "docs/nerve_path.html")
    print(f"верно: {len(got['ok'])}, исправлено: {len(got['fix'])}, вопросов: {len(got['ask'])}, устарели: {len(got['old'])}, без текста: {len(got['empty'])}")
    for k in got["fix"]:
        if k.startswith("test:"):
            print("  проверить правила «где искать»:", k)
