"""Live regional page for a running monitor (increment 96).

``LiveView`` keeps the last ``max_s`` seconds of the stream plus the alarms so far and renders the regional page on demand
(at most every ``min_interval_s``).  ``serve`` exposes it over a local HTTP server: ``/`` shell, ``/frame`` the page,
``/state.json`` status.  The page keeps its state (band, metric, window, language) in the URL hash, so the periodic
reload does not reset the viewer's choices; with "follow" on the newest window is shown, with it off the page is frozen.
Nothing leaves the machine: the server binds to 127.0.0.1.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import numpy as np

SHELL = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroLens live</title><style>html,body{margin:0;height:100%}iframe{border:0;width:100%;height:100%}</style></head>
<body><iframe id="f" src="/frame" title="live"></iframe></body></html>"""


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

    def state(self) -> dict:
        with self._lock:
            return {"t_end_s": round(self._t_end, 1), "n_alarms": len(self._alarms), "finished": self.finished, "channels": len(self._names or [])}

    def _snapshot(self):
        with self._lock:
            if not self._chunks:
                return None
            x = np.concatenate(self._chunks, axis=1)
            names, fs, t0, t_end = list(self._names), self._fs, self._t_buf0, self._t_end
            al = []
            for a in self._alarms:
                if a["t_end"] <= t0:
                    continue
                b = dict(a)
                b["t_start"] = max(0.0, a["t_start"] - t0)
                b["t_end"] = max(0.0, a["t_end"] - t0)
                al.append(b)
        return x, names, fs, t0, t_end, al

    def render(self, force: bool = False) -> str:
        now = time.time()
        if not force and self._html is not None and (now - self._html_t < self.min_interval_s or self._html_tend == self._t_end):
            return self._html
        snap = self._snapshot()
        if snap is None:
            return "<!doctype html><meta charset=utf-8><body style='font-family:system-ui;padding:2em'>Ожидание данных потока…<script>setTimeout(()=>location.reload(),2000)</script>"
        x, names, fs, t0, t_end, al = snap
        from ..outputs.regional_view import build_view, render_html

        try:
            view = build_view(x, names, fs, {}, win_s=self.win_s, title=self.title, age_years=self.age_years,
                              monitor={"alarms": al, "seizure_burden": None, "warnings": []} if al else None)
        except ValueError as exc:      # e.g. fewer than 8 standard electrodes
            self.error = str(exc)
            return f"<!doctype html><meta charset=utf-8><body style='font-family:system-ui;padding:2em'>Региональная карта недоступна: {json.dumps(str(exc), ensure_ascii=False)[1:-1]}"
        view["live"] = {"updated": time.strftime("%H:%M:%S"), "t_end_s": round(t_end, 1), "buffer_s": round(x.shape[1] / fs, 1),
                        "offset_s": round(t0, 1), "reload_s": self.reload_s, "finished": self.finished}
        self._html, self._html_t, self._html_tend = render_html(view), now, self._t_end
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
            elif path == "/state.json":
                self._send(json.dumps(live.state()), "application/json")
            else:
                self._send("not found", "text/plain", 404)

    srv = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
