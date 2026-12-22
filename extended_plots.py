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


A = np.load(OUT / "segments_extra.npz")
P = A["P"]
Q = A["Q"]
OK = A["ok"]
metrics = A["metrics"]
V = np.load(OUT / "extra.npz")
il = V["il"]
ir = V["ir"]
X = V["primary"]
Y = V["mix"]
base = V["base"]
ok = X[:, 0] > 0


def getarm(k, i, h, mode, res=0, n=81):
    f = np.load(OUT / f"reserve_{res}.npz")
    a = Arm("lr"[k])
    a.lo += np.deg2rad(res)
    a.hi -= np.deg2rad(res)
    mid = (P[i] + GRID[h]) * 0.5
    mid[2] = 0.18
    seq, va = way(
        a,
        f["Q"][k, i, 1][None],
        f["h"][k, list(ids).index(h), 1][None],
        mode,
        mid[None],
        n,
    )
    assert va[0]
    seq = seq[0, :: 1 if not k else -1]
    p, d = a.fk(seq)
    return (
        np.linspace(0, 1, n),
        seq,
        p * 1000,
        np.rad2deg(np.arccos(np.clip(d @ a.goal, -1, 1))),
    )


def coord(ax):
    ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("横向 y / mm")
    ax.set_ylabel("前向 x / mm")
    grid(ax, True)


def headline(ax, t):
    ax.set_title(t, pad=7)


def quant(ax, d, k, label):
    c = np.sort(d)
    ax.plot(
        c,
        np.arange(1, len(c) + 1) * 100 / len(c),
        ["-", "--", "-."][k],
        label=label,
        color=colors[k],
    )
    grid(ax)
    ax.set_ylabel("累计比例 / %")


f, aa = axes(1, 2, 3.65)
for k, a in enumerate(aa):
    t, q, p, e = getarm(k, [3, 7][k], 85, 1)
    for j in range(7):
        a.plot(
            t,
            np.rad2deg(q[:, j]),
            color=colors[j],
            ls=["-", "--", "-.", ":"][j % 4],
            label="J" + str(j + 1),
        )
    a.axvline(0.5, color="0.55", lw=0.9, ls=":")
    grid(a)
    a.set_ylim(-122, 137)
    a.set_ylabel("关节角 / °")
    a.set_xlabel("归一化进度 t")
    headline(a, "(a)  左臂送件" if not k else "(b)  右臂转运")
    if not k:
        a.legend(
            ncol=4,
            loc="upper center",
            columnspacing=0.9,
            handlelength=1.25,
            handletextpad=0.3,
        )
save("angles")
f, aa = axes(1, 2, 3.42)
for k, (h, b) in enumerate([(85, 0), (123, 0), (85, 1)]):
    t, q, p, e = getarm(1, 7, h, b)
    for a, u in zip(aa, [p[:, 2], e]):
        curve(a, t, u, k, ["原位直连", "换位直连", "原位抬升"][k], False)
for a, label, title, lim in zip(
    aa,
    ["参考点高度 / mm", "方向偏差 / °"],
    ["(a)  右臂高度", "(b)  右臂方向"],
    [120, 15],
):
    a.axhline(lim, color="0.4", ls=":", lw=1.5)
    grid(a)
    a.set_ylabel(label)
    a.set_xlabel("归一化进度 t")
    headline(a, title)
aa[1].set_ylim(-0.3, 17.8)
aa[1].legend(loc="center", bbox_to_anchor=(0.5, 0.65), ncol=1)
save("rightcost")
f, aa = axes(1, 2, 3.36)
for k, a in enumerate(aa):
    for j, (site, b) in enumerate([(85, 0), (123, 0), (85, 1)]):
        t, q, p, e = getarm(k, [3, 7][k], site, b)
        d = np.r_[0, np.abs(np.diff(q, axis=0)).sum(1).cumsum()]
        curve(a, t, d, j, ["原位直连", "换位直连", "原位抬升"][j], False)
    a.set_xlabel("归一化进度 t")
    a.set_ylabel("段内累计转角 / rad")
    grid(a)
    headline(a, ["(a)  左臂送件", "(b)  右臂接取"][k])
aa[0].legend(loc="upper left")
save("turns")
f, aa = axes(1, 2, 3.52)
for k, a in enumerate(aa):
    for j, (site, b) in enumerate([(85, 0), (123, 0), (85, 1)]):
        t, q, p, e = getarm(k, [3, 7][k], site, b)
        a.plot(
            p[:, 1],
            p[:, 0],
            color=colors[j],
            ls=["-", "--", "-."][j],
            label=["原位直连", "换位直连", "原位抬升"][j],
        )
        a.plot(p[40, 1], p[40, 0], marker="os^"[j], ms=6, color=colors[j], mfc="white")
    coord(a)
    a.set_ylim(320, 615)
    headline(a, ["(a)  起点至中转位", "(b)  中转位至目标"][k])
    if not k:
        a.legend(loc="upper left")
save("planes")
f, aa = axes(1, 2, 3.3)
for k, a in enumerate(aa):
    t, q, p, e = getarm(k, [3, 7][k], 85, 1)
    d = np.linalg.norm(np.diff(p, axis=0), axis=1) * 80
    a.plot(t[1:] - 0.00625, d, c=colors[k])
    a.axvline(0.5, color=K, ls=":")
    grid(a)
    a.set_xlabel("归一化进度 t")
    a.set_ylabel("单位进度位移 / mm")
    headline(a, ["(a)  左臂", "(b)  右臂"][k])
save("pace")
# source/destination assignments
f, aa = axes(2, 1, 6.4)
for k, a in enumerate(aa):
    ok1 = OK if k == 0 else np.load(OUT / "reserve_2.npz")["pok"]
    for j, mask in enumerate(
        [~ok1.any(0), ok1[0] & ~ok1[1], ok1[1] & ~ok1[0], ok1.all(0)]
    ):
        a.scatter(
            P[mask, 1] * 1000,
            P[mask, 0] * 1000,
            s=14 + 5 * j,
            c=["#ccd2d7", B, O, G][j],
            marker=["x", "o", "^", "s"][j],
            lw=0.8,
            label=["两臂未过", "左臂", "右臂", "两臂"][j],
        )
    coord(a)
    headline(a, ["(a)  原始限位", "(b)  各关节保留 2°"][k])
    a.legend(loc="center left", bbox_to_anchor=(1, 0.5))
save("cloud")
f, aa = axes(1, 2, 3.45)
mask = V["valid"] & (V["Z"] >= 120) & (V["T"] <= 15) & (V["eligible"] >= 80)
for n, tit, k in [(2, "同型", 0), (4, "分臂", 1)]:
    quant(aa[0], mask[:n].sum((0, 2)), k, tit)
    quant(aa[1], mask[:n].any(0).sum(1), k, tit)
for a, title, x in zip(
    aa, ["(a)  合格组合总数", "(b)  至少一种模式合格的位置数"], ["候选数", "中转位数"]
):
    a.set_xlabel(x)
    headline(a, title)
    a.legend(loc="upper left")
save("candidate")
f, a = axes(h=3.8)
ii = np.lexsort([P[il, 1], P[il, 0]])
rows = np.array(
    [
        ((X[:, 1] == k) & (Y[:, 1] == m) & ok).sum() * 2
        for k in [0, 1]
        for m in [0, 1, 2, 3]
    ]
).reshape(2, 4)
matrix(
    a,
    rows,
    ["两臂直连", "两臂抬升", "仅右臂抬升", "仅左臂抬升"],
    ["同型直连", "同型抬升"],
    ",d",
)
a.set_xlabel("允许两臂分别选择后的模式", labelpad=9)
save("trans")
f, aa = axes(1, 2, 3.55)
for k, (u, v) in enumerate([(base, X), (X, Y), (base, Y)]):
    quant(aa[0], (u - v)[ok, 4], k, ["分步减同型", "同型减分臂", "分步减分臂"][k])
    quant(aa[1], (v - u)[ok, 5], k, ["同型减分步", "分臂减同型", "分臂减分步"][k])
for a, n, lab in zip(
    aa, ["(a)  转角节省量", "(b)  最低高度增量"], ["转角差 / rad", "高度差 / mm"]
):
    grid(a)
    a.set_xlabel(lab)
    headline(a, n)
    a.legend(loc="lower right")
    a.axvline(0, c="0.5", ls=":", lw=0.8)
save("benefit")
f, aa = axes(1, 2, 3.4)
for k, a in enumerate(aa):
    a.hexbin(
        X[ok, 4],
        Y[ok, 4] if not k else Y[ok, 8] - X[ok, 8],
        cmap=cm,
        bins="log",
        gridsize=28,
        mincnt=1,
        linewidths=0.15,
    )
    if not k:
        a.plot([22, 55], [22, 55], lw=1, ls="--", c=O)
    else:
        a.axhline(0, lw=1, ls="--", c=O)
    a.set_xlabel("同型累计转角 / rad")
    a.set_ylabel(["分臂累计转角 / rad", "分臂减同型段长 / mm"][k])
    headline(a, ["(a)  两种转角的配对值", "(b)  末端段长变化"][k])
save("paired")
f, aa = axes(1, 2, 3.45)
for j, a in enumerate(aa):
    for k, (l, r0) in enumerate([(3, 7), (15, 320), (347, 190)]):
        i = np.flatnonzero((il == l) & (ir == r0))[0]
        u, v = X[i], Y[i]
        for n, w in enumerate([u, v]):
            mk = [0, 1, j, 1 - j][int(w[1])]
            t, q, p, e = getarm(j, [l, r0][j], int(w[2]), mk)
            if k == 0:
                continue
            a.plot(
                t,
                p[:, 2],
                color=colors[k - 1],
                ls=["-", "--"][n],
                label=["", "15→320", "347→190"][k] + ["  同型", "  分臂"][n],
            )
    a.set_xlabel("归一化进度 t")
    a.set_ylabel("末端高度 / mm")
    grid(a)
    headline(a, ["(a)  左臂", "(b)  右臂"][j])
    a.axhline(120, color=K, ls=":")
    a.set_ylim(112, 260)
aa[0].legend(
    ncol=2, loc="upper center", fontsize=8.1, columnspacing=0.7, handlelength=1.4
)
save("examples")


d = read("subsets")
f, aa = axes(1, 2, 3.7)
for a, field, label, title in zip(
    aa,
    ["n", "mean_score"],
    ["通过比例 / %", "方向得分均值"],
    ["(a)  任务覆盖", "(b)  方向得分"],
):
    results = []
    for j in range(1, 9):
        sub = np.array([float(v[field]) for v in d if int(v["k"]) == j])
        if field == "n":
            sub *= 100 / 33930
        results.append(np.percentile(sub, [0, 50, 100]))
        a.scatter(
            j + np.linspace(-0.17, 0.17, len(sub)) if len(sub) > 1 else [j],
            np.sort(sub),
            color="#7b9cb0",
            s=9,
            alpha=0.65,
            linewidths=0.1,
        )
    y = np.array(results)
    a.fill_between(range(1, 9), y[:, 0], y[:, 2], color="#cbdfe9", alpha=0.4)
    a.plot(range(1, 9), y[:, 1], "o-", color=B, ms=4, label="中位数")
    grid(a)
    a.set_xlabel("开放位置数")
    a.set_xticks(range(1, 9))
    a.set_ylabel(label)
    headline(a, title)
save("subsets")
f, a = axes(h=3.65)
for k in range(1, 9):
    s = [x for x in d if int(x["k"]) == k]
    a.scatter(
        [float(v["rad"]) for v in s],
        [int(v["n"]) / 339.30 for v in s],
        s=31 if k < 8 else 75,
        label=str(k),
        marker=["o", "s", "^", "d", "v", "P", "X", "*"][k - 1],
        alpha=0.8,
        edgecolors="white",
        lw=0.4,
        c=[plt.get_cmap("viridis")((k - 1) / 9)],
    )
a.set_ylabel("任务通过比例 / %")
a.set_xlabel("各自通过任务的平均累计转角 / rad")
a.legend(title="开放位置数", ncol=4, loc="lower right")
grid(a, True)
save("layouts")
f, aa = axes(1, 2, 3.85)
pair = np.full((8, 8), np.nan)
for v in d:
    if int(v["k"]) != 2:
        continue
    u, w = [list(ids).index(int(z)) for z in v["sites"].split()]
    pair[u, w] = pair[w, u] = int(v["n"]) / 339.30
a = aa[0]
a.imshow(pair, cmap=cm, vmin=83, vmax=100)
a.set_xticks(range(8), ids)
a.set_yticks(range(8), ids)
headline(a, "(a)  两个空位的覆盖率 / %")
for (i, j), v in np.ndenumerate(pair):
    a.text(
        j,
        i,
        "–" if i == j else f"{v:.1f}",
        ha="center",
        va="center",
        color="white" if v >= 94 else K,
        fontsize=7.6,
    )
a = aa[1]
for j, (c, m) in enumerate([(65, 86), (66, 123), (85, 104)]):
    for u in [c, m]:
        p = GRID[u] * 1000
        a.scatter(p[1], p[0], marker="os^"[j], color=colors[j], s=45)
        a.annotate(
            "H" + str(u),
            (p[1], p[0]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    a.plot(GRID[[c, m], 1] * 1000, GRID[[c, m], 0] * 1000, c=colors[j], ls="--", lw=1)
a.set_xlim(-84, 72)
a.set_ylim(340, 528)
coord(a)
headline(a, "(b)  三组位置的空间关系")
save("duos")
con = read("constraints")
f, a = axes(h=4.15)
rates = np.array([float(d["nm"]) / 339.3 for d in con[:63]]).reshape(9, 7)
matrix(
    a,
    rates,
    ["5", "7.5", "10", "12.5", "15", "17.5", "20"],
    range(110, 151, 5),
    ".1f",
    (65, 100),
)
a.set_xlabel("方向偏差上限 / °")
a.set_ylabel("高度下限 / mm")
save("limits")
f, a = axes(h=4.15)
delta = np.array([int(d["nm"]) - int(d["n"]) for d in con[:63]]).reshape(9, 7)
matrix(
    a, delta, ["5", "7.5", "10", "12.5", "15", "17.5", "20"], range(110, 151, 5), "d"
)
a.set_xlabel("方向偏差上限 / °")
a.set_ylabel("高度下限 / mm")
save("increments")
spacing = sorted(
    [
        v
        for v in con
        if float(v["height"]) == 120
        and float(v["tilt"]) == 15
        and float(v["joint_margin"]) == 0
    ],
    key=lambda v: float(v["spacing"]),
)
f, aa = axes(1, 2, 3.62)
for a, fields, label, title in zip(
    aa,
    [("n", "nm"), ("rad", "radm")],
    ["任务通过比例 / %", "共同任务平均转角 / rad"],
    ["(a)  间隔条件与覆盖", "(b)  间隔条件与转角"],
):
    for i, fl in enumerate(fields):
        curve(
            a,
            [float(v["spacing"]) for v in spacing],
            [float(v[fl]) / (339.3 if fl[0] == "n" else 1) for v in spacing],
            i,
            ["同型", "分臂"][i],
        )
    a.axvline(80, lw=0.86, ls=":", c=K)
    a.set_xlabel("端点排除半径 / mm")
    a.set_ylabel(label)
    grid(a)
    headline(a, title)
    a.legend()
save("clearance")
f, aa = axes(1, 2, 3.6)
for k, a in enumerate(aa):
    p = np.rad2deg(hq[k, :, 1])
    arm = Arm("lr"[k])
    v = np.minimum(np.rad2deg(arm.hi) - p, p - np.rad2deg(arm.lo))
    matrix(a, v, ["J" + str(z + 1) for z in range(7)], ids, ".1f", (0, 70))
    headline(a, ["(a)  左臂上方位", "(b)  右臂上方位"][k])
    a.set_ylabel("中转位编号")
save("gap")
res = read("reserve")
margins = [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]
f, a = axes(h=4.2)
arr = []
for m in margins:
    d0 = np.load(OUT / f"reserve_{m}.npz")
    arr.append(np.where(d0["o"].all(0), d0["r"], np.nan))
a.imshow(arr, aspect="auto", vmin=0, vmax=6, cmap=cm)
a.set_xticks(range(8), ids)
a.set_yticks(range(10), margins)
for (i, j), v in np.ndenumerate(arr):
    a.text(
        j,
        i,
        "–" if np.isnan(v) else str(int(v)),
        ha="center",
        va="center",
        color="white" if v >= 4 else K,
    )
a.set_ylabel("各轴限位内缩量 / °")
a.set_xlabel("中转位编号")
save("remain")
f, a = axes(h=3.98)
for j, field in enumerate(["ends", "geometric", "common", "mix"]):
    curve(
        a,
        margins,
        [int(i[field]) / 339.3 for i in res[:10]],
        j,
        ["两端有解", "存在空位", "同型合格", "分臂合格"][j],
    )
a.set_ylabel("占原跨臂任务的比例 / %")
a.set_xlabel("各轴限位内缩量 / °")
a.set_xticks([0, 1, 2, 3, 4, 5, 6, 8, 10])
grid(a)
a.legend(ncol=2, loc="lower left")
save("ladder")
f, aa = axes(1, 2, 3.55)
for j, a in enumerate(aa):
    for k, m in enumerate([0, 2, 6]):
        b = np.load(OUT / f"reserve_{m}.npz")
        q = np.rad2deg(b["h"][j, 4, 1])
        curve(a, np.arange(1, 8), q, k, str(m) + "°")
    a.set_xlabel("关节编号")
    a.set_ylabel("关节角 / °")
    a.set_xticks(range(1, 8))
    grid(a)
    headline(a, ["(a)  左臂 H85", "(b)  右臂 H85"][j])
    a.legend(ncol=3, loc="upper center", columnspacing=1)
    a.set_ylim(-95, 114)
save("h85")
dense = read("dense_extra")
f, aa = axes(1, 2, 3.45)
for a, p, q, lab, head, labels in [
    (aa[0], "low", "z05", "最低高度 / mm", "(a)  末端高度", ["最小值", "第 5 百分位"]),
    (
        aa[1],
        "peak",
        "t95",
        "最大方向偏差 / °",
        "(b)  接近方向",
        ["最大值", "第 95 百分位"],
    ),
]:
    for k, key in enumerate([p, q]):
        curve(a, margins[:8], [float(v[key]) for v in dense], k, labels[k])
    a.set_xlabel("各轴限位内缩量 / °")
    a.set_ylabel(lab)
    grid(a)
    headline(a, head)
    a.legend()
save("tails")
f, aa = axes(1, 2, 3.6)
for k, a in enumerate(aa):
    for j, m in enumerate([0, 2, 6]):
        d0 = np.loadtxt(OUT / f"dense_{m}.csv", delimiter=",", skiprows=1)
        quant(a, d0[:, 4 + k], j, "内缩 " + str(m) + "°")
    a.set_xlabel(["最低高度 / mm", "最大方向偏差 / °"][k])
    a.legend(loc="upper left")
    headline(a, ["(a)  两臂高度的较小值", "(b)  两臂偏差的较大值"][k])
save("tightcdf")
f, aa = axes(1, 2, 3.45)
for k, a in enumerate(aa):
    for j, m in enumerate([0, 2, 6]):
        t, q, p, e = getarm(k, [3, 7][k], 85, 0 if k == 0 and m == 0 else 1, m)
        curve(a, t, p[:, 2], j, str(m) + "°", False)
    a.set_xlabel("归一化进度 t")
    a.set_ylabel("参考点高度 / mm")
    grid(a)
    a.set_ylim(115, 207)
    a.legend(ncol=3, loc="upper center")
    headline(a, ["(a)  左臂", "(b)  右臂"][k])
    a.axhline(120, ls=":", color=K, lw=0.8)
save("tightcase")
seeds = np.loadtxt(OUT / "seeds.csv", delimiter=",", skiprows=3)
f, a = axes(h=4.22)
bands(
    a,
    seeds[:, [7, 8, 15]].T,
    [str(int(x)) for x in seeds[:, 0]],
    ["分步", "同型联合", "分臂联合"],
    "平均累计转角 / rad",
)
a.legend(ncol=3, bbox_to_anchor=(0.5, 1), loc="lower center")
save("repeat")
f, aa = axes(1, 2, 3.62)
for k, a in enumerate(aa):
    j = 9 if k == 0 else 16
    a.plot(range(1, 11), seeds[:, j], "o", color=colors[k], mfc="white")
    a.axhline(seeds[:, j].mean(), color=colors[k], label="十组均值")
    a.axhline([5.729826, 1.756427][k], c=K, ls="--", label="原测试集")
    grid(a)
    a.set_xticks(range(1, 11))
    a.set_ylim([(4.1, 7.5), (0.77, 2.1)][k])
    a.set_xlabel("追加实验组号")
    a.set_ylabel("平均转角降幅 / %")
    headline(a, ["(a)  分步改为同型", "(b)  同型改为分臂"][k])
    a.legend(loc="lower left", ncol=2, handlelength=1.2)
save("repeatdelta")
f, a = axes(h=4.2)
bands(
    a,
    [
        [int(v[key]) * 100 / int(v["tasks"]) for v in res[10:]]
        for key in ["ends", "geometric", "mix"]
    ],
    [str(int(x)) for x in seeds[:, 0]],
    ["端点通过", "有间隔合格的空位", "分臂通过"],
    "占该组跨臂任务的比例 / %",
)
a.legend(ncol=3, bbox_to_anchor=(0.5, 1), loc="lower center")
save("repeattight")
