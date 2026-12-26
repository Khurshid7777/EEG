"""Picture for the letter to the neurophysiologist: the path of the signal on a real open recording (OpenNeuro ds004388, CC0; increment 164).

    python scripts/draw_arm_path.py <arm.json> <curves.npz> <participants.tsv> <out.png>
"""
import csv
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID, BLUE, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#fcfcfb"
ROWS = (("N9", "arm", "Плечо"), ("N13", "neck", "Шея"), ("N20", "cortex", "Кора справа"))


def main(res, curves, people, out):
    rows = [r for r in json.load(open(res, encoding="utf-8"))["rows"] if "error" not in r and all(r[p]["trusted"] for p, _, _ in ROWS)]
    arm = {int(r["participant_id"][4:]): r["arm_length"] for r in csv.DictReader(open(people, encoding="utf-8"), delimiter="\t")}
    mean = {p: np.mean([r[p]["ms"] for r in rows]) for p, _, _ in ROWS}
    one = min(rows, key=lambda r: sum(abs(r[p]["ms"] - mean[p]) for p, _, _ in ROWS))          # the most usual person, not the prettiest curve
    z = np.load(curves)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(11, 5.6), facecolor=SURFACE)
    g = fig.add_gridspec(3, 2, width_ratios=(1.35, 1), hspace=.28, wspace=.22, left=.07, right=.97, top=.84, bottom=.13)
    t = z[f"p{one['person']}_t"]
    w = (t >= 4) & (t <= 35)
    axes = []
    for i, (p, key, name) in enumerate(ROWS):
        a = fig.add_subplot(g[i, 0], sharex=axes[0] if axes else None, facecolor=SURFACE)
        axes.append(a)
        y = -z[f"p{one['person']}_{key}"]
        ms = one[p]["ms"]
        v = y[np.argmin(np.abs(t - ms))]
        a.axhline(0, color=GRID, lw=1)
        a.plot(t[w], y[w], color=BLUE, lw=2)
        a.plot([ms], [v], "o", ms=8, color=BLUE, mec=SURFACE, mew=2)
        lo, hi = y[w].min(), y[w].max()
        a.set_ylim(lo - .1 * (hi - lo), hi + .32 * (hi - lo))
        a.annotate(f"{p}: {ms:.1f} мс".replace(".", ","), (ms, v), xytext=(8, 4), textcoords="offset points", weight="bold")
        a.set_title(name, loc="left", fontsize=10, color=MUTED, pad=3)
        a.set_ylabel("мкВ", fontsize=9)
        a.spines[["top", "right", "bottom"]].set_visible(False)
        a.spines["left"].set_color(GRID)
        a.tick_params(length=0, labelbottom=i == 2)
        a.yaxis.set_major_locator(plt.MaxNLocator(3))
        a.yaxis.set_major_formatter(lambda q, _: f"{-q:g}".replace("-0", "0", 1) if q == 0 else f"{-q:g}".replace("-", "−").replace(".", ","))
    axes[2].set_xlabel("мс после раздражения нерва у запястья")
    b = fig.add_subplot(g[:, 1], facecolor=SURFACE)
    for p, _, name in ROWS:
        q = [(float(arm[r["person"]]), r[p]["ms"]) for r in rows if arm[r["person"]] not in ("n/a", "")]
        x, y = np.array(q).T
        k = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        b.plot(x, y, "o", ms=8, color=BLUE, mec=SURFACE, mew=1.5)
        b.plot(xx, np.polyval(k, xx), color=BLUE, lw=2, alpha=.5)
        b.text(xx[1] + .8, np.polyval(k, xx[1]), f"{p}\n{name.split()[0].lower()}", va="center", color=INK)
    b.set_xlim(None, xx[1] + 5)
    b.set_ylim(0, 23)
    b.yaxis.set_major_locator(plt.MultipleLocator(5))
    b.grid(axis="y", color=GRID, lw=1)
    b.set_axisbelow(True)
    b.spines[["top", "right", "left"]].set_visible(False)
    b.spines["bottom"].set_color(GRID)
    b.tick_params(length=0)
    b.set_xlabel("длина руки, см")
    b.set_title("Время ответа, мс", loc="left", fontsize=10, color=MUTED)
    fig.text(.07, .945, "Путь сигнала от левого запястья до коры: настоящая запись", fontsize=14, weight="bold")
    fig.text(.07, .895, "Слева один человек, 500 раздражений, минус вверх. Справа 29 человек: чем длиннее рука, тем позже ответ.".replace("29", str(len(rows))), color=MUTED)
    fig.text(.07, .02, "Данные: Nierula и соавт., OpenNeuro ds004388, CC0. Здоровые люди; это пример, а не норма.", fontsize=8, color=MUTED)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print("person", one["person"], "n", len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
