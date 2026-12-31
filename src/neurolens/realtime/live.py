"""Live regional page for a running monitor (increment 96).

``LiveView`` keeps the last ``max_s`` seconds of the stream plus the alarms so far and renders the regional page on demand
(at most every ``min_interval_s``).  ``serve`` exposes it over a local HTTP server: ``/`` shell, ``/frame`` the page,
``/state.json`` status.  The page keeps its state (band, metric, window, language) in the URL hash, so the periodic
reload does not reset the viewer's choices; with "follow" on the newest window is shown, with it off the page is frozen.
Nothing leaves the machine: the server binds to 127.0.0.1.
"""
from __future__ import annotations

import html
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlsplit

import numpy as np

SHELL = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroLens live</title><style>html,body{margin:0;height:100%}iframe{border:0;width:100%;height:100%}</style></head>
<body><iframe id="f" src="/frame" title="live"></iframe></body></html>"""


# increment 172: the narrowed promise is routine EEG of adults; the monitor says it is outside it
RESEARCH_LINE = ('<div id="research" style="background:#eef1f4;color:#333;padding:4px 12px;font:13px system-ui,sans-serif">'
                 "Монитор — исследовательская функция: он не заменяет наблюдение за пациентом. / "
                 "Monitor — tadqiqot funksiyasi: bemorni kuzatish o‘rnini bosmaydi.</div>")


SHIFT_LINK = '<div style="background:#eef1f4;padding:0 12px 6px;font:14px system-ui,sans-serif"><a style="color:#1f4e8c" href="/shift" target="_blank">Сводка за смену / Navbat xulosasi</a></div>'


def stream_banner(st: dict) -> str:
    """Banner shown above the live page when the input stream is degraded / unreliable (RU/UZ; colour is not the only carrier: text + sign)."""
    bad = st["status"] == "unreliable"
    head = ("⚠ Данные потока ненадёжны / Oqim ma'lumotlari ishonchsiz" if bad else "△ Проблемы входного потока / Kirish oqimi muammolari")
    rs = "; ".join(st["reasons_ru"])
    ru = html.escape(rs) + (f" · каналы: {html.escape(', '.join(st['bad_channels']))}" if st["bad_channels"] else "")
    uz = html.escape("; ".join(st["reasons_uz"]))
    note = html.escape(st["note_ru"] + " / " + st["note_uz"]) if bad else ""
    col = "#c62828" if bad else "#b26a00"
    return (f'<div id="streambar" role="alert" style="background:{col};color:#fff;padding:6px 12px;font:14px system-ui,sans-serif">'
            f"<b>{head}</b><br>{ru}<br><span style='opacity:.9'>{uz}</span>" + (f"<br><b>{note}</b>" if note else "") + "</div>")


# Increment 166: the one alarm that is told in large type at the top of the page.
RANK = {"status_epilepticus": 6, "seizure": 5, "burst_suppression": 4, "suppression": 4, "periodic_fast": 3, "iic": 3, "periodic_discharges": 2, "pulse_unverified": 1}
RECENT_S = 600.0                      # an alarm of the last ten minutes goes before any older one


def headline(alarms: list[dict], now: float) -> Optional[dict]:
    """The most serious alarm of the last ten minutes, the latest of its kind; without one, the same choice among the older alarms.
    A later but milder alarm must not hide a seizure: it is named in "others"."""
    if not alarms:
        return None
    rank = lambda a: RANK.get(a["type"], 4 if a.get("severity") == "critical" else 0)  # noqa: E731
    near = [a for a in alarms if now - a["t_end"] <= RECENT_S]
    pool, last = near or alarms, {}
    for a in sorted(pool, key=lambda a: a["t_end"]):
        last[a["type"]] = a
    order = sorted(last.values(), key=lambda a: (-rank(a), -a["t_end"]))
    ago = lambda a: round(max(0.0, now - a["t_end"]), 1)  # noqa: E731
    top = order[0]
    return {"id": top.get("id", ""), "type": top["type"], "sev": top.get("severity", ""), "t0": round(top["t_start"], 1), "ago_s": ago(top), "recent": bool(near),
            "n": sum(a["type"] == top["type"] for a in pool), "others": [{"type": a["type"], "ago_s": ago(a)} for a in order[1:]]}


class LiveView:
    def __init__(self, win_s: float = 10.0, max_s: float = 1800.0, min_interval_s: float = 3.0, title: str = "NeuroLens — живой мониторинг",
                 age_years: Optional[float] = None, reload_s: float = 5.0):
        self.win_s, self.max_s, self.min_interval_s, self.title, self.age_years, self.reload_s = win_s, max_s, min_interval_s, title, age_years, reload_s
        self._chunks: list[np.ndarray] = []
        self._names: Optional[list[str]] = None
        self._fs = 0.0
        self._t_end = 0.0
        self._t_buf0 = 0.0
        self._alarms: list[dict] = []
        self._lock = threading.Lock()
        self._html: Optional[str] = None
        self._html_t = 0.0
        self._html_tend = -1.0
        self.error: Optional[str] = None
        self.finished = False
        self._heart: dict[str, dict] = {}     # increment 165: final answers about the heart rate, by alarm
        self.shift = None                    # increment 189: ShiftLog, the page /shift
        self._sc = None                 # increment 132: own stream self-check (neurolens.realtime.selfcheck) fed from the observer calls

    # observer for RealtimeMonitor
    def __call__(self, data, names, fs, t_end, alarms) -> None:
        with self._lock:
            self._names, self._fs, self._t_end = list(names), float(fs), float(t_end)
            self._chunks.append(np.asarray(data, dtype=np.float32))
            n = sum(c.shape[1] for c in self._chunks)
            drop = n - int(self.max_s * fs)
            while drop > 0 and self._chunks and self._chunks[0].shape[1] <= drop:
                drop -= self._chunks[0].shape[1]
                self._chunks.pop(0)
                self._t_buf0 += 0.0  # recomputed below
            n = sum(c.shape[1] for c in self._chunks)
            self._t_buf0 = self._t_end - n / fs
            self._alarms = [a.model_dump(mode="json") if hasattr(a, "model_dump") else dict(a) for a in alarms]
            try:
                from .selfcheck import StreamSelfCheck

                if self._sc is None or self._sc.channel_names != self._names or self._sc.fs != self._fs:
                    self._sc = StreamSelfCheck(list(self._names), float(fs))
                x = np.asarray(data, dtype=np.float64)
                self._sc.update(x, self._t_end - x.shape[1] / fs, time.monotonic())
            except Exception as exc:      # noqa: BLE001  the diagnosis must never break the live page
                self.error = f"selfcheck: {exc}"[:120]

    def _n_seizure(self) -> int:
        return sum(a["type"] in ("seizure", "status_epilepticus") for a in self._alarms)

    def state(self) -> dict:
        with self._lock:
            return {"t_end_s": round(self._t_end, 1), "n_alarms": len(self._alarms), "n_seizure": self._n_seizure(), "finished": self.finished, "channels": len(self._names or []),
                    "stream": self._sc.status() if self._sc is not None else None}

    def _snapshot(self):
        with self._lock:
            if not self._chunks:
                return None
            x = np.concatenate(self._chunks, axis=1)
            names, fs, t0, t_end = list(self._names), self._fs, self._t_buf0, self._t_end
            al, true = [], {}
            for a in self._alarms:
                true[a.get("id", "")] = (a["t_start"] - t0, a["t_end"] - t0)
                if a["t_end"] <= t0:
                    continue
                b = dict(a)
                b["t_start"] = max(0.0, a["t_start"] - t0)
                b["t_end"] = max(0.0, a["t_end"] - t0)
                al.append(b)
            told = {"n_alarms": len(self._alarms), "n_seizure": self._n_seizure()}
        return x, names, fs, t0, t_end, al, true, told

    def render(self, force: bool = False) -> str:
        now = time.time()
        if not force and self._html is not None and (now - self._html_t < self.min_interval_s or self._html_tend == self._t_end):
            return self._html
        snap = self._snapshot()
        if snap is None:
            return "<!doctype html><meta charset=utf-8><body style='font-family:system-ui;padding:2em'>Ожидание данных потока…<script>setTimeout(()=>location.reload(),2000)</script>"
        x, names, fs, t0, t_end, al, true, told = snap
        dur = x.shape[1] / fs
        top = headline(al, dur)
        # raw traces that must be on the page: the newest ones, those of the alarm at the top, then of the other alarms, latest first
        must = [dur] + ([top["t0"], top["t0"] + 25.0] if top else []) + [a["t_start"] for a in reversed(al)]
        from ..outputs.regional_view import build_view, render_html

        try:
            view = build_view(x, names, fs, {}, win_s=self.win_s, title=self.title, age_years=self.age_years,
                              monitor={"alarms": al, "seizure_burden": None, "warnings": []} if al else None,
                              live={"alarms": true, "heart": self._heart, "finished": self.finished, "must": must})
        except ValueError as exc:      # e.g. fewer than 8 standard electrodes
            self.error = str(exc)
            return f"<!doctype html><meta charset=utf-8><body style='font-family:system-ui;padding:2em'>Региональная карта недоступна: {json.dumps(str(exc), ensure_ascii=False)[1:-1]}"
        for a in (view["monitor"] or {}).get("alarms", []):
            if a.get("heart") and a["heart"]["final"]:
                self._heart[a["id"]] = a["heart"]
            if top and a["id"] == top["id"]:
                top["heart"] = a.get("heart")
        st = self.state()["stream"]
        view["live"] = {"at": time.time(), "top": top, **told, "stream": st["status"] if st else "ok", "updated": time.strftime("%H:%M:%S"), "t_end_s": round(t_end, 1), "buffer_s": round(x.shape[1] / fs, 1),
                        "offset_s": round(t0, 1), "reload_s": self.reload_s, "finished": self.finished}
        page = render_html(view)
        warn = stream_banner(st) if st and st["status"] != "ok" else ""
        page = page.replace("<body>", "<body>" + warn + RESEARCH_LINE + (SHIFT_LINK if self.shift is not None else ""), 1)
        self._html, self._html_t, self._html_tend = page, now, self._t_end
        return self._html


def serve(live: LiveView, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, body: str, ctype: str = "text/html; charset=utf-8", code: int = 200):
            b = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?")[0].split("#")[0]
            if path == "/":
                self._send(SHELL)
            elif path == "/frame":
                self._send(live.render())
            elif path == "/shift" and live.shift is not None:
                want = parse_qs(urlsplit(self.path).query).get("hours", [""])[0]
                self._send(live.shift.page(float(want) if want.replace(".", "", 1).isdigit() and float(want) > 0 else 12.0, links=False))
            elif path == "/state.json":
                self._send(json.dumps(live.state()), "application/json")
            else:
                self._send("not found", "text/plain", 404)

        def do_POST(self):  # noqa: N802
            """Only the answers of the shift page, and only from that page: another site open in the browser must not write here."""
            own = f"{host}:{self.server.server_address[1]}"
            if self.path != "/shift/answer" or live.shift is None:
                return self._send("not found", "text/plain", 404)
            size = self.headers.get("Content-Length", "")
            if (self.headers.get("Host") not in (own, own.replace("127.0.0.1", "localhost")) or self.headers.get("Origin", "http://" + self.headers.get("Host", "")) != "http://" + self.headers.get("Host", "")
                    or self.headers.get("Content-Type", "").split(";")[0] != "application/json" or not size.isdigit() or int(size) > 2000):
                return self._send("refused", "text/plain", 403)
            try:
                live.shift.answer(json.loads(self.rfile.read(int(size))))
            except ValueError:
                return self._send("not an answer", "text/plain", 400)
            except OSError:
                return self._send("not saved", "text/plain", 500)
            self._send("ok", "text/plain")

    srv = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
