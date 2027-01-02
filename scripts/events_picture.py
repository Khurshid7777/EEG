"""One moment, four recordings at once: what tells a seizure, a faint, a functional seizure, a tremor and chills apart. Drawn, not recorded.

    python scripts/events_picture.py OUT.png"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T = np.linspace(-10, 50, 6000)
INK, MUTED, KEY, WASH = "#1f2937", "#6b7280", "#1d4ed8", "#dbeafe"
TRACKS = ["Отвечает ли\nчеловек", "Мозг\n(ЭЭГ)", "Сердце\n(ЭКГ)", "Мышца\n(ЭМГ)"]
rng = np.random.default_rng(3)
noise = np.convolve(rng.normal(size=T.size), np.ones(12) / 12, "same") * 3
on = lambda a, b, s=.8: 1 / (1 + np.exp(-(T - a) / s)) / (1 + np.exp((T - b) / s))  # noqa: E731
alpha = np.sin(2 * np.pi * 1.6 * T) * .28 + noise * .07


def beats(rate):
    """Heart beats as strokes; ``rate`` strokes per second of the drawing."""
    ph = np.cumsum(rate) * (T[1] - T[0])
    return np.where(np.diff(np.floor(ph), prepend=np.floor(ph[0])) > 0, 1.0, 0.0)


def bursts(rate, sharp=6):
    ph = np.cumsum(np.broadcast_to(rate, T.shape)) * (T[1] - T[0])
    return np.clip(np.sin(2 * np.pi * ph), 0, 1) ** sharp


muscle = rng.normal(size=T.size) * .33
calm = np.full(T.size, .55)
seize = on(0, 30)
EVENTS = [
    ("Большой эпилептический\nприступ", "первым меняется мозг", 1, (0, 33),
     [1 - on(0, 400), alpha * (1 - on(0, 50)) + on(0, 12) * np.sin(2 * np.pi * 2.4 * T) * .5 + on(12, 30) * (bursts(.55, 3) * 1.5 - .5) + on(31, 60) * np.sin(2 * np.pi * .2 * T) * .1,
      beats(calm + .6 * on(1, 48, 3)), muscle * (.06 + 1.5 * on(1, 12) + 2.2 * on(12, 30) * bursts(.6 - .012 * np.clip(T - 12, 0, 20), 3))]),
    ("Обморок\nс подёргиваниями", "первым меняется сердце", 2, (-5, 8),
     [1 - on(2, 14, .5), alpha * (1 - on(0, 17)) + on(1, 5) * np.sin(2 * np.pi * .7 * T) * .6 + on(12, 17) * np.sin(2 * np.pi * .7 * T) * .6,
      beats(calm * (1 - on(-4, 8, .5))), muscle * (.06 + 2.2 * sum(on(c, c + .5, .08) for c in (6, 7.6, 10.5)))]),
    ("Функциональный\nприступ", "мозг остаётся обычным", 1, (0, 40),
     [1 - .8 * on(0, 40), alpha + muscle * .22 * on(0, 40), beats(calm + .2 * on(0, 42, 3)),
      muscle * (.06 + on(0, 40) * (.5 + 1.1 * np.abs(np.sin(.23 * T + np.sin(.5 * T)))) * (.5 + bursts(.8 + .25 * np.sin(.4 * T), 1)))]),
    ("Дрожание", "ровный ритм в мышце", 3, (-10, 50), [np.ones(T.size), alpha, beats(calm), muscle * (.06 + 2.2 * bursts(.75, 2))]),
    ("Озноб при жаре", "человек отвечает", 0, (-10, 50), [np.ones(T.size), alpha, beats(calm + .35), muscle * (.15 + .9 * np.abs(np.sin(.9 * T) * np.sin(.37 * T + 1)) + .3)]),
]

if __name__ == "__main__":
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(4, 5, figsize=(15, 7.4), sharex=True, gridspec_kw={"wspace": .06, "hspace": .12, "left": .075, "right": .995, "top": .8, "bottom": .125})
    for j, (name, tell, key, (a, b), rows) in enumerate(EVENTS):
        for i, y in enumerate(rows):
            x = ax[i, j]
            main = i == key
            if main:
                x.axvspan(a, b, color=WASH, lw=0)
            x.plot(T, y, color=KEY if main else INK, lw=1.1 if i == 0 else .7)
            x.set_ylim(*[(-.15, 1.25), (-1.25, 1.25), (-.3, 1.3), (-1.9, 1.9)][i])
            x.set_xlim(-10, 50)
            x.set_yticks([])
            x.tick_params(length=0, labelsize=9, colors=MUTED)
            for s in x.spines.values():
                s.set_color("#e5e7eb")
            if j == 0:
                x.set_ylabel(TRACKS[i], rotation=0, ha="right", va="center", fontsize=10.5, color=INK, labelpad=8)
        ax[0, j].set_title(name, fontsize=12, color=INK, fontweight="bold", pad=24)
        ax[0, j].text(.5, 1.06, tell, transform=ax[0, j].transAxes, ha="center", fontsize=10, color=INK)
        ax[3, j].set_xticks([0, 20, 40])
    fig.text(.075, .955, "Один момент, четыре записи сразу", fontsize=16, fontweight="bold", color=INK)
    fig.text(.53, .07, "секунды от начала", ha="center", fontsize=9.5, color=MUTED)
    fig.text(.075, .012, "Нарисовано программой, это не записи людей. Ритмы замедлены, чтобы их было видно.\nПри обмороке пауза сердца бывает не всегда, иногда падает только давление. Синим выделена строка, которая говорит больше всего.", fontsize=9.5, color=MUTED)
    fig.savefig(sys.argv[1], dpi=130, facecolor="white")
