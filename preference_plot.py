"""Figures for the paired comparisons, constraint sweeps and extra test sets."""

from advanced import *
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter

plt.rcParams.update(
    {
        "font.family": [
            "DejaVu Sans",
            next(
                (
                    f
                    for f in ["SimSun", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
                    if f in {a.name for a in font_manager.fontManager.ttflist}
                ),
                "DejaVu Sans",
            ),
        ],
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "axes.grid": False,
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.unicode_minus": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9.2,
        "lines.linewidth": 1.65,
    }
)
B, O, G, M, K = ["#194d77", "#bc522c", "#14786b", "#7d3a61", "#333941"]
colors = [B, O, G, M, K, "#817231", "#5c7696"]
cm = LinearSegmentedColormap.from_list(
    "sea", ["#f4f8fa", "#b9d9dd", "#65a9af", "#28697a", "#163850"]
)


def axes(r=1, c=1, h=3.55):
    return plt.subplots(r, c, figsize=(7.24, h), layout="constrained")


def save(n):
    plt.savefig(OUT / (n + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.055)
    plt.close()


def grid(ax, x=False):
    ax.set_axisbelow(True)
    ax.grid(axis="both" if x else "y", ls="--", color="#d8dee2", lw=0.6)


def read(n):
    with (OUT / (n + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def matrix(ax, c, x, y, fmt=".0f", lim=None, cmap=cm):
    c = np.asarray(c)
    lo, hi = (c.min(), c.max()) if lim is None else lim
    im = ax.imshow(c, aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
    ax.set_xticks(np.arange(len(x)), x)
    ax.set_yticks(np.arange(len(y)), y)
    ax.tick_params(length=0)
    for (i, j), v in np.ndenumerate(c):
        ax.text(
            j,
            i,
            format(v, fmt),
            fontsize=9,
            color="white" if v > lo + 0.58 * (hi - lo) else K,
            ha="center",
            va="center",
        )
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def curve(ax, x, y, k, name, marker=True):
    ax.plot(
        x,
        y,
        ls=["-", "--", "-.", ":", "-"][k],
        color=colors[k],
        marker="os^vD"[k] if marker else "",
        ms=4.3,
        mfc="white",
        label=name,
    )


def bands(ax, y, t, x, lab):
    ax.set_yticks(range(len(t)), t)
    grid(ax, True)
    ax.set_xlabel(lab)
    ax.invert_yaxis()
    for k, d in enumerate(y):
        ax.plot(
            d,
            np.arange(len(t)),
            marker="os^v"[k],
            ms=5,
            color=colors[k],
            mfc="white",
            ls="",
            label=x[k],
        )
    for i, row in enumerate(np.array(y).T):
        ax.plot([min(row), max(row)], [i, i], color="#adb8c0", lw=1, zorder=1)


y = read("preferred")
fig, aa = axes(1, 2, 3.6)
for k in (0, 1):
    values = [s for s in y if int(s["preserve"]) == 1 - k and int(s["height"]) <= 145]
    for a, field in zip(aa, ["below125", "cost"]):
        curve(
            a,
            [float(s["height"]) for s in values],
            [float(s[field]) for s in values],
            k,
            ["保留方向分", "优先高度"][k],
            False,
        )
for a, l, n in zip(
    aa,
    ["低于 125 mm 的任务数", "平均累计转角 / rad"],
    ["(a)  低余量任务", "(b)  转角代价"],
):
    a.axvline(125, c=K, lw=1, ls=":")
    a.set_xlabel("期望高度 / mm")
    a.set_ylabel(l)
    a.set_title(n)
    a.legend(loc="upper right" if a == aa[0] else "upper left")
    grid(a)
save("pref")
