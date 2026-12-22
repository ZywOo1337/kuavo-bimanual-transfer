"""Generate research figures from the saved model and results using Matplotlib."""

from run import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, Circle
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "font.family": [
            "DejaVu Sans",
            next(
                (
                    font
                    for font in [
                        "SimSun",
                        "Noto Sans CJK SC",
                        "Microsoft YaHei",
                        "SimHei",
                    ]
                    if font in {f.name for f in font_manager.fontManager.ttflist}
                ),
                "DejaVu Sans",
            ),
        ],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "lines.linewidth": 1.7,
        "axes.unicode_minus": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    }
)
C = ["#194d77", "#bc522c", "#14786b", "#7d3a61", "#383838"]
g = "#cbd2d8"


def get(name):
    return json.loads((OUT / name).read_text())


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=270, bbox_inches="tight", pad_inches=0.055)
    plt.close(fig)


def axes(rows=1, cols=1, y=3.2):
    return plt.subplots(rows, cols, figsize=(7.32, y), layout="constrained")


def grid(a):
    a.set_axisbelow(True)
    a.grid(axis="y", color="#d2d7dc", lw=0.5, ls="--")


def formatxy(a):
    a.set_xlabel("横向位置 y / mm（左正右负）")
    a.set_ylabel("前向位置 x / mm")
    a.set_aspect("equal")
    a.invert_xaxis()


def bars(a, labels, v):
    grid(a)
    b = a.bar(
        np.arange(len(v)),
        v,
        width=0.56,
        facecolor="white",
        edgecolor="black",
        lw=0.85,
        zorder=3,
    )
    for p, t in zip(b, ["///", "...", "xxx", "\\\\", "++", "oo"]):
        p.set_hatch(t)
    for i, x in enumerate(v):
        a.text(i, x + 2.2, "%.2f" % x, ha="center", fontsize=9.3)
    a.set_ylim(0, 112)
    a.set_yticks(range(0, 101, 20))
    a.set_xticks(np.arange(len(v)), labels)
    a.set_ylabel("通过比例 / %")


f = np.load(OUT / "ik.npz")
q = f["q"]
ok = f["ok"]
shared = np.flatnonzero(ok.all(0))
summary = get("summary.json")
m = get("test_holdout.json")
P = np.loadtxt(OUT / "test_holdout_points.csv", delimiter=",", skiprows=1)[:, 1:4]
fig, aa = axes(1, 2, 3.04)
for ind, a in enumerate(aa):
    for k, side in enumerate("lr"):
        arm = Arm(side)
        q0 = (
            np.array(
                [
                    *json.loads((D / "standing.json").read_text())["topics"][
                        "/sensors_data_raw"
                    ]["first"]["q_arms"]
                ][7 * k : 7 * k + 7]
            )
            if ind == 0
            else arm.ready
        )
        links = arm.fk(q0, links=True)[0] * 1000
        a.plot(
            links[:, 1],
            links[:, 2],
            "-o",
            color=C[k],
            ms=5,
            mfc="white",
            mew=1.3,
            lw=2.5,
            label="左臂" if k == 0 else "右臂",
        )
        a.scatter(links[-1, 1], links[-1, 2], s=38, marker="D", zorder=9, c=C[k])
        a.plot([0, links[0, 1]], [424.5] * 2, color="#444", lw=1)
    a.plot([0, 0], [0, 424.5], color="#888", lw=0.9, ls="--")
    a.set_title(
        ["(a)  实机关节记录的正运动学重建", "(b)  准备角对应的模型姿态"][ind], pad=7
    )
    a.set_ylim(-340, 500)
    a.set_xlim(560, -560)
    a.set_xlabel("横向 y / mm")
    a.set_ylabel("高度 z / mm")
    grid(a)
    a.legend(
        ncol=2,
        loc="lower center" if ind else "center",
        columnspacing=1.2,
        handlelength=1.1,
        handletextpad=0.25,
        fontsize=8.6,
    )
save(fig, "postures")
fig, a = axes(y=2.98)
grid(a)
for k, s in enumerate("lr"):
    a.plot(
        np.arange(1, 8),
        summary[s]["span_deg"],
        ["o-", "s--"][k],
        ms=5,
        mfc="white",
        color=C[k],
        label=["左臂", "右臂"][k],
    )
a.set_xticks(range(1, 8))
a.set_xlabel("臂关节序号")
a.set_ylabel("窗口内关节角极差 / (°)")
a.set_ylim(0, 0.026)
a.legend(ncol=2, loc="upper center")
save(fig, "span")
fig, a = axes(y=4.05)
colors = ["#efefef", "#f1c5a4", "#97bdd6", "#116b60"]
a.imshow(
    (2 * ok[0] + ok[1]).reshape(10, 19),
    extent=(-380, 380, 240, 640),
    origin="lower",
    cmap=ListedColormap(colors),
    interpolation="nearest",
)
a.set_xticks(Y[::2])
a.set_yticks(X[::2])
a.set_xticks(np.arange(-380, 381, 40), minor=True)
a.set_yticks(np.arange(240, 641, 40), minor=True)
a.grid(which="minor", color="white", lw=0.9)
a.tick_params(which="minor", length=0)
for k in shared:
    a.text(
        GRID[k, 1] * 1000,
        GRID[k, 0] * 1000,
        str(k),
        fontsize=8,
        color="white",
        ha="center",
        va="center",
    )
formatxy(a)
a.legend(
    handles=[
        Patch(color=c, label=t)
        for c, t in zip(colors, ["未通过 60", "仅右臂 61", "仅左臂 61", "双臂 8"])
    ],
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.0),
)
save(fig, "map")
fig, a = axes(y=3.1)
vals = f["probe"][:, shared]
v = vals[0].astype(int) * 2 + vals[1]
a.imshow(
    v,
    cmap=ListedColormap(colors),
    interpolation="nearest",
    aspect="auto",
    vmin=0,
    vmax=3,
)
a.set_yticks(range(8), [str(k) for k in shared])
a.set_xticks(range(6), ["+x", "+y", "+z", "−x", "−y", "−z"])
a.set_ylabel("中转位编号")
a.set_xlabel("20 mm 试探方向")
for i0 in range(8):
    for j0 in range(6):
        n = v[i0, j0]
        a.text(
            j0,
            i0,
            ["—", "R", "L", "LR"][n],
            fontsize=8.6,
            ha="center",
            va="center",
            color="white" if n == 3 else "#161616",
        )
a.tick_params(length=0)
save(fig, "probe")
fig, a = axes(y=2.94)
grid(a)
for k, name in enumerate(["shortest", "planar", "robust"]):
    r = get("summary_open.json")["methods"][name]
    y = [100 * r[str(mm)]["rate"] for mm in (10, 20, 30)]
    a.plot(
        [10, 20, 30],
        y,
        ["s--", "^:", "o-"][k],
        label=["转角优先", "四向试探", "六向试探"][k],
        color=C[k],
        ms=6,
        mfc="white",
    )
a.set_xticks([10, 20, 30])
a.set_xlabel("球面扰动半径 / mm")
a.set_ylabel("关键位姿通过率 / %")
a.legend(ncol=3, loc="lower left")
a.set_ylim(65, 100)
save(fig, "radius")
mat = np.loadtxt(OUT / "pairs.csv", skiprows=1, delimiter=",").reshape(4, 28, -1)
avg = mat[:, :, 4:].mean(0) * 100 / (7424 * 32)
fig, aa = axes(1, 2, 3.62)
for k, a in enumerate(aa):
    arr = np.full((8, 8), np.nan)
    for (s, t), vv in zip(mat[0, :, 1:3], avg):
        i0, j0 = np.searchsorted(shared, [s, t])
        arr[i0, j0] = vv[2] - vv[k]
    a.imshow(arr, interpolation="nearest", cmap="RdBu", norm=TwoSlopeNorm(0, -10, 60))
    a.set_xticks(range(1, 8), shared[1:])
    a.set_yticks(range(7), shared[:-1])
    a.set_xlim(0.48, 7.52)
    a.set_ylim(6.52, -0.52)
    for u, vv in zip(*np.where(~np.isnan(arr))):
        x = arr[u, vv]
        a.text(
            vv,
            u,
            "0" if abs(x) < 0.01 else f"{x:+.1f}",
            fontsize=8.2,
            color="white" if x > 35 or x < -5 else "#202020",
            ha="center",
            va="center",
        )
    a.set_title(["(a)  相对转角优先", "(b)  相对邻近基准点"][k])
    a.set_xlabel("候选位 B")
    a.set_ylabel("候选位 A")
save(fig, "pairs")
fig, aa = axes(1, 2, 3.26)
for k, (a, u, arm) in enumerate(zip(aa, [3, 7], [Arm("l"), Arm("r")])):
    x = path(arm, P[[u]], arm.ready, 65, True)[0][0, 1]
    s = 0 if k == 0 else 1
    for idx, (station, style) in enumerate([(85, 0), (123, 0), (85, 1)]):
        y = q[s, station, 1]
        mid = (P[u] + GRID[station]) / 2
        mid[2] = 0.18
        z = arm.ik(mid[None], (x + y) * 0.5, 65)[0][0]
        way = [x, z, y] if style else [x, y]
        al = np.linspace(0, 1, 41 if style else 81)[:, None]
        arr = np.concatenate(
            [
                ((1 - al) * v + al * w)[1 if j0 else 0 :]
                for j0, (v, w) in enumerate(zip(way, way[1:]))
            ]
        )
        height = arm.fk(arr)[0][:, 2] * 1000
        if k:
            height = height[::-1]
        a.plot(
            np.linspace(0, 1, len(height)),
            height,
            ["--", ":", "-"][idx],
            color=C[idx],
            label=["原方案", "分步筛选", "联合选择"][idx],
        )
    a.axhline(120, color="#333", ls="-.", lw=0.9)
    a.set_title(["(a)  左臂送至中转位", "(b)  右臂送至目标"][k])
    a.set_xlabel("归一化插值进度")
    a.set_ylabel("末端高度 / mm")
    a.set_ylim(96, 198)
    grid(a)
    if k == 0:
        a.legend(
            loc="lower left",
            ncol=3,
            fontsize=8.5,
            columnspacing=0.6,
            handlelength=1.3,
            handletextpad=0.3,
        )
save(fig, "case")
fig, a = axes(y=3.02)
bars(
    a,
    ["初选直连", "换位直连", "原位双路径", "仅抬升换位", "联合选择"],
    [
        100 * m[k] / m["cross"]
        for k in ("base", "resite", "same_via", "only_midpoint", "refined")
    ],
)
save(fig, "test")
fig, a = axes(y=3.12)
grid(a)
for k, name in enumerate(["初选直连", "换位直连", "联合选择"]):
    mm = [110, 120, 130, 140]
    a.plot(
        mm,
        [100 * m["z" + str(x)][k] / m["cross"] for x in mm],
        ["s--", "^:", "o-"][k],
        ms=6,
        mfc="white",
        label=name,
        color=C[k],
    )
a.set_xticks(mm)
a.set_ylabel("搬运段通过率 / %")
a.set_xlabel("检查高度下限 / mm")
a.set_ylim(0, 108)
a.legend(loc="lower left", ncol=3)
save(fig, "threshold")
fig, a = axes(y=3.06)
grid(a)
for k, v0 in enumerate(
    [
        [
            float(r["low_after_mm"])
            for r in rows("test_holdout_jobs.csv")
            if r["method"] != "defer"
        ],
        [float(r["min_z_mm"]) for r in rows("test_joint_choice.csv")],
    ]
):
    v = np.sort(v0)
    a.plot(
        v,
        100 * np.arange(1, len(v) + 1) / len(v),
        ["--", "-"][k],
        label=["分步筛选", "联合选择"][k],
        color=C[k],
    )
a.axvline(125, c="#333", lw=0.9, ls=":")
a.set_xlim(120, 151)
a.set_ylim(0, 103)
a.set_xlabel("两段搬运中的最低点 / mm")
a.set_ylabel("累计任务占比 / %")
a.legend(loc="upper left")
save(fig, "cdf")
fig, a = axes(y=3.25)
for k in [85, 199]:
    px, py = P[k, :2] * 1e3
    a.add_patch(
        Circle(
            (py, px),
            80,
            fc=C[0 if k == 85 else 1],
            ec=C[0 if k == 85 else 1],
            lw=1.3,
            alpha=0.17,
        )
    )
    a.scatter(py, px, c="k", marker="x")
    a.annotate(
        "起点 S" if k == 85 else "目标 G",
        (py, px),
        xytext=(-14, 8),
        textcoords="offset points",
    )
for k in shared:
    px, py = GRID[k, :2] * 1e3
    a.scatter(py, px, color=C[2], s=19)
    a.annotate(str(k), (py, px), xytext=(4, -2), textcoords="offset points", fontsize=8)
formatxy(a)
a.set_xlim(200, -200)
a.set_ylim(300, 550)
grid(a)
save(fig, "reject")
print("Figures ready")
# Arm links and sampled wrist positions at the midpoint of each transport in the worked case.
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(8.4, 3.85), layout="constrained")
for panel, side, u in [(1, "l", 3), (2, "r", 7)]:
    ax = fig.add_subplot(1, 2, panel, projection="3d")
    arm = Arm(side)
    ind = panel - 1
    src = path(arm, P[[u]], arm.ready, 65, True)[0][0, 1]
    dst = q[ind, 85, 1]
    md = (P[u] + GRID[85]) / 2
    md[2] = 0.18
    qm = arm.ik(md[None], (src + dst) * 0.5, 65)[0][0]
    al = np.linspace(0, 1, 41)[:, None]
    pathq = np.vstack([(1 - al) * src + al * qm, ((1 - al) * qm + al * dst)[1:]])
    wrist = arm.fk(pathq)[0] * 1000
    for x in (src, dst):
        v = arm.fk(x, links=True)[0] * 1000
        ax.plot(*v.T, color="#84919d", lw=1, ls="--", alpha=0.8)
    v = arm.fk(qm, links=True)[0] * 1000
    ax.plot(*v.T, "-o", lw=2.9, ms=4.1, color=C[ind], mfc="white", mew=1.1)
    ax.plot(*wrist.T, color=C[2], lw=2.4)
    for pt, name in [(P[u], "S" if ind == 0 else "G"), (GRID[85], "H")]:
        a, b, c = pt * 1000
        ax.scatter(a, b, c, color="#262626", s=13)
        ax.text(a, b, c - 38, name, ha="center", va="center")
    ax.set_xlim(-40, 590)
    ax.set_ylim(-390, 390)
    ax.set_zlim(20, 520)
    ax.set_box_aspect((1, 1.1, 0.75))
    ax.set_xticks([0, 250, 500])
    ax.set_yticks([-300, 0, 300])
    ax.set_zticks([100, 300, 500])
    ax.set_xlabel("x / mm", labelpad=-3)
    ax.set_ylabel("y / mm", labelpad=-3)
    ax.set_zlabel("z / mm", labelpad=-3)
    ax.tick_params(pad=-2, labelsize=8.6)
    ax.view_init(elev=25, azim=42 if panel == 1 else 138)
    for b in [ax.xaxis, ax.yaxis, ax.zaxis]:
        b.pane.set_facecolor((0.98, 0.98, 0.98, 1))
        b._axinfo["grid"].update(color="#d1d7dc", linewidth=0.5)
    ax.set_title(["(a)  左臂从 S 送到 H", "(b)  右臂从 H 送到 G"][ind], y=0.92)
save(fig, "arm3d")
