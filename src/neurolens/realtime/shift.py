"""Shift summary of a running monitor (increment 189): one page for the hand-over of a patient.

``ShiftLog`` listens to the same stream as the live page (observer of ``RealtimeMonitor``) and changes nothing in the alarms. Every
10 s it notes whether the signal can be relied on, which electrodes cannot, the amplitude and the share of slow waves. Unlike the
banner of the live page, an electrode that came back is counted only for the time it was off."""
from __future__ import annotations

import datetime as dt
import html
import json
import secrets
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .selfcheck import LIMITS

BLOCK_S = 10
NAMES = {"seizure": "Возможный приступ", "status_epilepticus": "Возможный эпилептический статус", "burst_suppression": "Вспышка-подавление", "suppression": "Подавление",
         "iic": "Периодические волны, пограничные с приступом", "periodic_fast": "Частые периодические разряды", "periodic_discharges": "Периодические разряды",
         "pulse_unverified": "Ровные волны, похожи на пульс: сверьте"}
ANSWERS = ("yes", "no", "unsure")
RED = ("seizure", "status_epilepticus")


def _reminder(kind: str) -> float:
    from ..pipeline.config_loader import load_configs

    if not hasattr(_reminder, "rules"):
        _reminder.rules = load_configs().realtime
    return float(_reminder.rules.rule_for(kind).refractory_s)


def episodes(alarms: list[dict]) -> list[dict]:
    """Alarms of one kind that follow each other as reminders are one episode."""
    out, last = [], {}
    for a in sorted(alarms, key=lambda a: a["t_start"]):
        e = last.get(a["type"])
        if e and a["t_start"] - e["t1"] <= _reminder(a["type"]):
            e["t1"], e["n"] = max(e["t1"], a["t_end"]), e["n"] + 1
        else:
            e = last[a["type"]] = {"id": a["id"], "type": a["type"], "t0": a["t_start"], "t1": a["t_end"], "n": 1, "fragment": a.get("fragment_path"), "message": (a.get("message") or {}).get("ru", "")}
            out.append(e)
    return out


class ShiftLog:
    def __init__(self, start: dt.datetime | None = None, save_to: str | Path | None = None, every_s: float = 600.0, answers_to: str | Path | None = None):
        self.start, self.save_to, self.every_s = start, Path(save_to) if save_to else None, every_s
        self.answers_to, self.answers = Path(answers_to) if answers_to else None, {}      # alarm id -> the last answer
        self.minutes: dict[int, dict] = {}              # minute of the stream -> what was seen in it
        self.alarms: list[dict] = []
        self.t0: float | None = None
        self.t_end, self.error, self.key = 0.0, None, secrets.token_hex(6)
        self._part: list[np.ndarray] = []
        self._part_t = 0.0
        self._saved = 0.0

    def __call__(self, data, names, fs, t_end, alarms) -> None:
        try:
            self._add(np.asarray(data, dtype=float), list(names), float(fs), float(t_end))
        except Exception as exc:  # noqa: BLE001 - the page must never stop the alarms
            self.error = f"{type(exc).__name__}: {exc}"[:120]
            self._part = []
        try:
            self.alarms = [a.model_dump(mode="json") if hasattr(a, "model_dump") else dict(a) for a in alarms]
            if self.save_to and t_end - self._saved >= self.every_s:
                self.save(t_end)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"[:120]

    def answer(self, said) -> None:
        """A doctor's answer about one alarm: one line in ``answers_<session>.jsonl``. Anything else is a ValueError."""
        if self.answers_to is None or not isinstance(said, dict) or said.get("value") not in ANSWERS:
            raise ValueError("not an answer")
        e = next((e for e in episodes(self.alarms) if e["id"] == said.get("id")), None)
        if e is None:
            raise ValueError("no such alarm")
        self.answers_to.mkdir(parents=True, exist_ok=True)
        line = {"session": self.key, "id": e["id"], "type": e["type"], "t0": e["t0"], "t1": e["t1"], "value": said["value"], "at": dt.datetime.now().isoformat(timespec="seconds")}
        with open(self.answers_to / f"answers_{self.key}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.answers[e["id"]] = said["value"]

    def save(self, t_end: float | None = None) -> None:
        self._saved = self.t_end if t_end is None else t_end
        self.save_to.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.save_to.with_suffix(".tmp")
        tmp.write_text(self.page(), encoding="utf-8")
        tmp.replace(self.save_to)                        # a reader never meets half a page

    def _add(self, x, names, fs, t_end) -> None:
        if x.ndim != 2 or x.shape[0] != len(names) or fs <= 0:
            raise ValueError("data and channel names do not agree")
        t = t_end - x.shape[1] / fs
        if self.t0 is None:
            self.t0 = t
        have = sum(p.shape[1] for p in self._part)
        if have and (abs(self._part_t + have / fs - t) > LIMITS["gap_tol_s"] or self._part[0].shape[0] != x.shape[0]):
            self._part, have = [], 0                     # a break: an unfinished block is dropped
        if not have:
            self._part_t = t
        self._part.append(x)
        self.t_end = max(self.t_end, t_end)
        n = int(round(BLOCK_S * fs))
        if have + x.shape[1] < n:
            return
        whole = np.concatenate(self._part, axis=1)
        while whole.shape[1] >= n:
            self._block(whole[:, :n], names, fs, self._part_t)
            whole = whole[:, n:]
            self._part_t += n / fs
        self._part = [whole] if whole.shape[1] else []

    def _block(self, x, names, fs, t) -> None:
        from ..layer1_ingest.electrodes import is_eeg_channel

        idx = [i for i, n in enumerate(names) if is_eeg_channel(n)]
        m = self.minutes.setdefault(int(t // 60), {"seen": 0, "bad": 0, "off": Counter(), "amps": [], "slows": []})
        m["seen"] += BLOCK_S
        good = []
        for i in idx:
            c = x[i]
            if np.isfinite(c).all() and LIMITS["flat_sd_uv"] <= (sd := float(np.std(c))) <= LIMITS["noisy_sd_uv"] and float(np.median(np.abs(c))) <= LIMITS["sat_abs_uv"]:
                good.append(i)
            else:
                m["off"][names[i]] += BLOCK_S
        if len(good) < 2 or 1 - len(good) / len(idx) >= LIMITS["bad_channel_fraction"]:
            m["bad"] += BLOCK_S
            return
        y = x[good] - x[good].mean(axis=0)
        y = (y - y.mean(axis=1, keepdims=True)) * np.hanning(y.shape[1])
        f, p = np.fft.rfftfreq(y.shape[1], 1 / fs), np.abs(np.fft.rfft(y, axis=1)) ** 2
        band = lambda a, b: p[:, (f >= a) & (f < b)].sum(axis=1)  # noqa: E731
        total = band(1, 30)
        m["amps"].append(float(np.median(np.sqrt(2 * total / y.shape[1] / (np.hanning(y.shape[1]) ** 2).sum()))))
        m["slows"].append(float(np.median(band(1, 8) / np.maximum(total, 1e-12))))
        m["amp"], m["slow"] = float(np.median(m["amps"])), float(np.median(m["slows"]))

    def summary(self, hours: float | None = None) -> dict:
        t1 = self.t_end
        t0 = max(self.t0 or 0.0, t1 - hours * 3600) if hours else self.t0 or 0.0
        rows = {k: m for k, m in sorted(self.minutes.items()) if (k + 1) * 60 > t0}
        off = sum((m["off"] for m in rows.values()), Counter())
        seen = sum(m["seen"] for m in rows.values())
        waiting = max(0.0, t1 - self._part_t) if self._part else 0.0      # the last, unfinished block
        change = None
        ok = [(k, m) for k, m in rows.items() if "amp" in m]
        first, last = ([m for k, m in ok if a <= k * 60 < b] for a, b in ((t0, t0 + 3600), (t1 - 3600, t1)))
        if t1 - t0 >= 7200 and min(len(first), len(last)) >= 20:
            change = {q: tuple(round(float(np.median([m[q] for m in part])), 3) for part in (first, last)) for q in ("amp", "slow")}
        return {"t0": t0, "t1": t1, "rows": rows, "watched_s": seen, "bad_s": sum(m["bad"] for m in rows.values()),
                "missing_s": max(0, int(round((t1 - t0 - seen - waiting) / BLOCK_S)) * BLOCK_S), "electrodes": off.most_common(), "change": change,
                "episodes": [e for e in episodes(self.alarms) if e["t1"] > t0], "start": self.start, "key": self.key, "error": self.error, "answers": dict(self.answers), "keeps": self.answers_to is not None}

    def page(self, hours: float | None = None, links: bool = True) -> str:
        return render_shift(self.summary(hours), links)      # links=False: the page of the live server


def _long(s: float) -> str:
    m = int(round(s / 60))
    return f"{int(s)} с" if s < 60 else f"{m // 60} ч {m % 60} мин" if m >= 60 else f"{m} мин"


STYLE = """body{font:16px/1.45 system-ui,sans-serif;margin:0 auto;padding:18px;max-width:960px;color:#1b2430;background:#fff}h1{font-size:24px;margin:0}h2{font-size:18px;margin:26px 0 8px}
.n{color:#5b6675}.k{margin:12px 0;padding:0;list-style:none}.k li{padding:3px 0}.bad{color:#a3181f;font-weight:600}svg{width:100%;height:auto;display:block}table{border-collapse:collapse;width:100%}
td,th{padding:6px 10px 6px 0;border-top:1px solid #dde2e8;text-align:left;vertical-align:top}th{font-weight:600;border:0}.w{overflow-x:auto}.e{border-top:1px solid #dde2e8;padding:10px 0}
.e label{margin-right:16px;white-space:nowrap}input{width:18px;height:18px;vertical-align:-3px}textarea{width:100%;box-sizing:border-box;min-height:110px;font:inherit;padding:8px}button{font:inherit;padding:8px 14px}a{color:#1f4e8c}
@media print{button{display:none}body{padding:0}}"""


def _chart(s: dict, clock) -> str:
    t0, t1 = s["t0"], max(s["t1"], s["t0"] + 60)
    W, L, X = 975, 150, lambda t: 150 + (min(max(t, t0), t1) - t0) / (t1 - t0) * 800
    out, y = [], 6

    def lane(name, h, body):
        nonlocal y
        out.append(f'<rect x="{L}" y="{y}" width="800" height="{h}" fill="#f1f4f7"/><text x="0" y="{y + h / 2 + 5}" font-size="14">{name}</text>' + body(y, h))
        y += h + 8
    bars = lambda spans, col: lambda y0, h: "".join(f'<rect x="{X(a):.1f}" y="{y0}" width="{max(2.5, X(b) - X(a)):.1f}" height="{h}" fill="{col}"/>' for a, b in spans)  # noqa: E731
    lane("Приступ, статус", 24, bars([(e["t0"], e["t1"]) for e in s["episodes"] if e["type"] in RED], "#c62828"))
    lane("Другие тревоги", 24, bars([(e["t0"], e["t1"]) for e in s["episodes"] if e["type"] not in RED], "#c77700"))
    seen = {k: m["seen"] - m["bad"] for k, m in s["rows"].items()}
    lane("Сигнал ненадёжен", 24, bars([(k * 60, k * 60 + 60) for k in range(int(t0 // 60), int(np.ceil(t1 / 60))) if seen.get(k, 0) < 0.5 * (min(t1, k * 60 + 60) - max(t0, k * 60))], "#5b6675"))

    def curve(q, top):
        def body(y0, h):
            pts, run = [], []
            for k, m in s["rows"].items():
                if q in m:
                    if run and k - run[-1][0] > 3:
                        pts.append(run)
                        run = []
                    run.append((k, m[q]))
            return "".join('<polyline fill="none" stroke="#1f4e8c" stroke-width="1.5" points="' + " ".join(f"{X(k * 60 + 30):.1f},{y0 + h - min(1, v / top) * h:.1f}" for k, v in r) + '"/>' for r in [*pts, run] if r) \
                + f'<text x="{L - 6}" y="{y0 + 11}" font-size="11" text-anchor="end">{"100%" if q == "slow" else f"{top:.0f} мкВ"}</text><text x="{L - 6}" y="{y0 + h}" font-size="11" text-anchor="end">0</text>'
        return body
    amps = [m["amp"] for m in s["rows"].values() if "amp" in m]
    lane("Амплитуда", 70, curve("amp", max(5.0, float(np.percentile(amps, 98)) * 1.15 if amps else 5.0)))
    lane("Медленные волны", 70, curve("slow", 1.0))
    step = next(q for q in (60, 300, 900, 1800, 3600, 7200, 14400, 28800, 86400) if (t1 - t0) / q <= 9 or q == 86400)
    base = (s["start"].hour * 3600 + s["start"].minute * 60 + s["start"].second) if s["start"] else 0
    t = (np.ceil((t0 + base) / step)) * step - base
    while t <= t1:
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="6" y2="{y}" stroke="#1b2430" stroke-opacity=".18"/><text x="{X(t):.1f}" y="{y + 14}" font-size="13" text-anchor="middle">{clock(t)}</text>')
        t += step
    return f'<div class="w"><svg style="min-width:640px" viewBox="0 0 {W} {y + 20}" role="img" aria-label="Смена по времени: тревоги, надёжность сигнала, амплитуда и медленные волны">{"".join(out)}</svg></div>'


def render_shift(s: dict, links: bool = True) -> str:
    """``links``: to the pictures of the curves in ``fragments/`` next to the page."""
    esc = html.escape
    head = f'<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Сводка за смену</title><style>{STYLE}</style></head><body><h1>Сводка за смену</h1>'
    if not s["rows"]:
        return head + "<p>Данных ещё нет: нужно хотя бы 10 секунд записи.</p></body></html>"

    def clock(t):
        if s["start"]:
            return (s["start"] + dt.timedelta(seconds=float(t))).strftime("%H:%M")
        return f"{int(t) // 3600}:{int(t) // 60 % 60:02d}"
    ep, red = s["episodes"], [e for e in s["episodes"] if e["type"] == "seizure"]
    loose = s["bad_s"] + s["missing_s"]
    lines = [f"Наблюдение: {_long(s['t1'] - s['t0'])}, {clock(s['t0'])}–{clock(s['t1'])}" + ("" if s["start"] else " от начала записи") + "."]
    if loose:
        lines.append(f'<span class="bad">Сигнал был ненадёжен {_long(loose)}</span>' + (f", из них данных не было {_long(s['missing_s'])}" if s["missing_s"] else "") + ". В это время приступ мог пройти без тревоги.")
    if any(e["type"] == "status_epilepticus" for e in ep):
        lines.append('<span class="bad">Была тревога: возможный эпилептический статус.</span>')
    if ep:
        by = Counter(e["type"] for e in ep)
        lines.append("Эпизодов тревоги: " + "; ".join(f"{NAMES.get(k, k).lower()} — {n}" for k, n in sorted(by.items(), key=lambda q: (q[0] not in RED, -q[1]))) + ".")
        if red:
            lines.append(f"Последняя тревога о приступе: {clock(red[-1]['t0'])}. <span id=\"sum\"></span>")
    else:
        lines.append("Тревог не было.")
    if s["electrodes"]:
        lines.append("Плохой контакт: " + "; ".join(f"{esc(n)} {_long(t)}" for n, t in s["electrodes"][:6]) + (f" и ещё {len(s['electrodes']) - 6}" if len(s["electrodes"]) > 6 else "") + ".")
    if s["change"]:
        a, b = s["change"]["amp"], s["change"]["slow"]
        lines.append(f"Первый час и последний: амплитуда {a[0]:.0f} → {a[1]:.0f} мкВ, доля медленных волн {100 * b[0]:.0f} → {100 * b[1]:.0f}%. Она меняется и от сна, препаратов, движений.")
    if s["error"]:
        lines.append(f"Часть сводки могла не записаться: {esc(s['error'])}.")

    def hour(h):
        a, b = max(s["t0"], h), min(s["t1"], h + 3600)
        part = [m for k, m in s["rows"].items() if a <= k * 60 < b]
        seen = sum(m["seen"] - m["bad"] for m in part)
        val = lambda q: float(np.median([m[q] for m in part if q in m])) if any(q in m for m in part) else None  # noqa: E731
        amp, slow = val("amp"), val("slow")
        n = sum(a <= e["t0"] < b for e in ep if e["type"] in RED)
        return (f"<tr><td>{clock(a)}–{clock(b)}</td><td>{n or '—'}</td><td>{sum(a <= e['t0'] < b for e in ep if e['type'] not in RED) or '—'}</td><td>{_long(max(0, b - a - seen)) if b - a - seen >= BLOCK_S else '—'}</td>"
                f"<td>{'нет данных' if amp is None else f'{amp:.0f} мкВ'}</td><td>{'нет данных' if slow is None else f'{100 * slow:.0f}%'}</td></tr>")

    def one(e):
        link = f' · <a href="fragments/{esc(quote(Path(str(e["fragment"]).replace(chr(92), "/")).name))}">кривая</a>' if links and e.get("fragment") else ""
        rep = f", тревога повторялась {_long(e['t1'] - e['t0'])}" if e["n"] > 1 else ""      # one alarm: its 30 s are the window, not the seizure
        i = esc(e["id"])
        ask = "".join(f'<label><input type="radio" name="{i}" value="{v}"> {t}</label>' for v, t in (("yes", "подтвердилось"), ("no", "ложная"), ("unsure", "не ясно")))
        return f'<div class="e" data-k="{esc(e["type"])}"><b>{clock(e["t0"])}</b> {esc(NAMES.get(e["type"], e["message"] or e["type"]))}{rep}{link}<br>{ask}</div>'
    sends = s["keeps"] and not links
    where = ("Ответы о тревогах сохраняются в файл на этом компьютере. Заметка остаётся только в этом браузере: чтобы передать её, распечатайте страницу." if sends
             else "Ответы и заметка хранятся только в этом браузере. Чтобы передать их, распечатайте страницу." + (" В файл ответы попадают с живого экрана." if s["keeps"] else ""))
    table = "".join(hour(h) for h in np.arange(s["t0"], s["t1"], 3600))
    return head + f"""<ul class="k">{"".join(f"<li>{x}</li>" for x in lines)}</ul>
<p class="n">Если тревоги нет, это не значит, что приступа не было: на проверке монитор находил около 7 приступов из 10 и давал около 3 ложных тревог в час, а на обычных записях бодрствующих людей больше.
Это исследовательская функция, она не заменяет наблюдение за человеком.</p>
<h2>Вся смена по времени</h2>{_chart(s, clock)}
<h2>По часам</h2><div class="w"><table><tr><th>Время</th><th>Приступ, статус</th><th>Другие тревоги</th><th>Сигнал ненадёжен</th><th>Амплитуда</th><th>Медленные волны</th></tr>{table}</table></div>
<h2>Тревоги: что проверено</h2>{"".join(map(one, ep)) or "<p>Проверять нечего.</p>"}
<h2>Передать следующей смене</h2><textarea id="note" aria-label="Передать следующей смене"></textarea><p class="n" id="where">{where}</p><button onclick="print()">Распечатать</button>
<script>const K="neurolens-shift-"+{json.dumps(s["key"])};let S={{}};try{{S=JSON.parse(localStorage.getItem(K))||{{}}}}catch(e){{}}Object.assign(S,{json.dumps(s["answers"])});const R=[...document.querySelectorAll("input")],N=document.getElementById("note"),
keep=()=>{{try{{localStorage.setItem(K,JSON.stringify(S))}}catch(e){{}}show()}},
show=()=>{{R.forEach(r=>r.checked=S[r.name]===r.value);const z=[...document.querySelectorAll('[data-k="seizure"]')].map(d=>S[d.querySelector("input").name]),c=v=>z.filter(q=>q===v).length,o=document.getElementById("sum");
if(o)o.textContent="Проверено "+z.filter(Boolean).length+" из "+z.length+": подтвердилось "+c("yes")+", ложных "+c("no")+", не ясно "+c("unsure")+"."}};
const W=document.getElementById("where"),send=r=>fetch("/shift/answer",{{method:"POST",headers:{{"Content-Type":"application/json"}},body:JSON.stringify({{id:r.name,value:r.value}})}}).then(q=>{{if(!q.ok)throw 0}}).catch(()=>{{W.className="bad";W.textContent="Последний ответ не сохранился в файл. Проверьте, работает ли монитор, и ответьте ещё раз."}});
R.forEach(r=>r.onchange=()=>{{S[r.name]=r.value;keep();{"send(r)" if sends else ""}}});N.value=S.note||"";N.oninput=()=>{{S.note=N.value;keep()}};show()</script></body></html>"""
