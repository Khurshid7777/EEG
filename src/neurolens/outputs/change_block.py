"""What changed since the last EEG, for the case page (increment 194, docs/increment194_report.md).

The numbers and their limits are those of ``pipeline/serial.py`` (spread between two recordings of healthy people). Findings are compared
as the page shows them: the main ones, by kind. Nothing here says better or worse: that is for the doctor."""
from __future__ import annotations

from collections.abc import Mapping

from .case_dictionary import load_dictionary
from .case_model import _cut_of, _t, build_case

LONGER = 2.0        # one recording this many times longer finds more by itself
NOTES = {
    "sedatives": _t("Седативные препараты указаны только у одной из двух записей. Разница может быть от них.",
                    "Sedativ dorilar ikki yozuvdan faqat bittasida ko‘rsatilgan. Farq shundan bo‘lishi mumkin.",
                    "Sedative drugs are named for only one of the two recordings. The difference may come from them."),
    "length": _t("Записи сильно отличаются по длине. В более длинной находок больше просто поэтому.",
                 "Yozuvlar uzunligi juda farq qiladi. Uzunroq yozuvda topilmalar shuning uchun ham ko‘proq bo‘ladi.",
                 "The two recordings differ much in length. The longer one has more findings for that reason alone."),
    "band": _t("В одной из записей прибор или выгрузка срезали часть частот. Доли волн сравнивать ненадёжно.",
               "Yozuvlardan birida asbob yoki eksport chastotalarning bir qismini kesib tashlagan. To‘lqinlar ulushini solishtirish ishonchsiz.",
               "In one of the recordings the device or the export has cut a part of the frequencies. The shares of the waves cannot be compared reliably."),
    "age": _t("В прошлой записи возраст больше, чем в этой. Проверьте, не перепутан ли порядок записей или сам человек.",
              "Oldingi yozuvda yosh bu yozuvdagidan katta. Yozuvlar tartibi yoki bemor almashib qolmaganini tekshiring.",
              "The age in the earlier recording is higher than in this one. Check that the order of the recordings, or the person, is not mixed up."),
    "montage": _t("В одной из записей, возможно, перепутаны подписи электродов. Находки по сторонам сравнивать нельзя.",
                  "Yozuvlardan birida elektrod nomlari chalkashgan bo‘lishi mumkin. Tomonlar bo‘yicha topilmalarni solishtirib bo‘lmaydi.",
                  "In one of the recordings the electrode labels may be swapped. Findings cannot be compared by side."),
    "border": _t("В одной из записей оценка была у самой границы. Вывод мог смениться и без изменений у человека.",
                 "Yozuvlardan birida baho chegaraning o‘zida edi. Xulosa bemorda o‘zgarish bo‘lmasa ham almashishi mumkin.",
                 "In one of the recordings the score was right at the border. The conclusion may have changed without any change in the person."),
    "no_prior": _t("Прошлую запись программа не оценила, поэтому выводы и находки не сравниваются.",
                   "Oldingi yozuvni dastur baholamagan, shuning uchun xulosalar va topilmalar solishtirilmaydi.",
                   "The program did not assess the earlier recording, so conclusions and findings are not compared."),
    "no_now": _t("Эту запись программа не оценила, поэтому выводы и находки с прошлой не сравниваются.",
                 "Bu yozuvni dastur baholamagan, shuning uchun xulosalar va topilmalar oldingisi bilan solishtirilmaydi.",
                 "The program did not assess this recording, so conclusions and findings are not compared with the earlier one."),
}


def prior_view(result_json: Mapping, thresholds) -> dict:
    """What the block needs from a recording: no names, no file, no free text."""
    case, rec, score = build_case({**result_json, "serial_comparison": None}, load_dictionary(), thresholds), result_json.get("recording") or {}, result_json.get("record_score") or {}
    found = {}
    for f in case["findings"]:
        found.setdefault(f["code"], {"code": f["code"], "title": f["title"]})
    assessed = bool(case["verdict"]) and score.get("abnormal") is not None and bool(score.get("decides", True))
    return {"assessed": assessed, "abnormal": bool(score.get("abnormal")), "borderline": bool(score.get("borderline")), "findings": list(found.values()),
            "age": (rec.get("patient") or {}).get("age_years"), "duration_s": rec.get("duration_s"), "sedatives": bool((rec.get("context") or {}).get("sedatives")),
            "cut": sorted(_cut_of((rec.get("quality") or {}).get("flags") or [])), "montage": bool((result_json.get("montage_check") or {}).get("suspect"))}


def _shown(q: str, v) -> str | None:
    if v is None or (q == "pdr_hz" and not v > 0):
        return None
    return f"{v:.3g}" if q == "pdr_hz" else f"{100 * v:.0f}%" if "_rel_" in q else f"{v:.0f}"


def build_change(result_json: Mapping, thresholds) -> dict | None:
    cmp = result_json.get("serial_comparison")
    if not cmp:
        return None
    rows = [{"key": r["quantity"], "before": _shown(r["quantity"], r["prior"]), "now": _shown(r["quantity"], r["current"]), "mark": bool(r["exceeds"])} for r in cmp["quantities"]]
    out = {"rows": rows, "large": any(r["mark"] for r in rows), "verdict": None, "now": [], "before": [], "findings_compared": False, "notes": []}
    a = cmp.get("prior_view")
    if not a:
        return out                                            # only the summary of the earlier recording is known (REST)
    b = prior_view(result_json, thresholds)
    if a["assessed"] and b["assessed"]:
        out["verdict"] = {"before": "abnormal" if a["abnormal"] else "normal", "now": "abnormal" if b["abnormal"] else "normal"}
        was, now = {f["code"] for f in a["findings"]}, {f["code"] for f in b["findings"]}
        out["now"], out["before"], out["findings_compared"] = [f for f in b["findings"] if f["code"] not in was], [f for f in a["findings"] if f["code"] not in now], True
    long, short = max(a["duration_s"] or 0, b["duration_s"] or 0), min(a["duration_s"] or 0, b["duration_s"] or 0)
    say = [("no_prior", not a["assessed"]), ("no_now", a["assessed"] and not b["assessed"]), ("age", a["age"] is not None and b["age"] is not None and a["age"] > b["age"]),
           ("sedatives", a["sedatives"] != b["sedatives"]), ("band", a["cut"] != b["cut"]), ("length", short > 0 and long / short >= LONGER), ("montage", a["montage"] or b["montage"]),
           ("border", bool(out["verdict"]) and a["abnormal"] != b["abnormal"] and (a["borderline"] or b["borderline"]))]
    out["notes"] = [NOTES[k] for k, yes in say if yes]
    return out
