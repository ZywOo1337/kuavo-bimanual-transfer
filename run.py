"""Position uncertainty and dual-arm assignment study. Runs offline, no ROS or robot commands."""

from kinematics import *
from itertools import product
import csv, time

X = np.arange(260, 621, 40)
Y = np.arange(-360, 361, 40)
GRID = np.array(list(product(X, Y, [90])), float) / 1000
N = len(GRID)
SEED = 20261213
# Ordered, distinct source/destination pairs. Exclude likely overlapping footprints.
i, j = np.where(np.linalg.norm(GRID[:, None] - GRID[None, :], axis=2) >= 0.120 - 1e-8)


def write(name, columns, records):
    with open(OUT / name, "w", encoding="utf-8-sig", newline="") as fp:
        wr = csv.writer(fp)
        wr.writerow(columns)
        wr.writerows(records)


def path(arm, points, seed, steps, second=False):
    # Two poses per location. End-effector wrist roll is unconstrained.
    xyz = np.repeat(points, 2, axis=0)
    xyz[1::2, 2] += 0.060
    q, v = arm.ik(xyz, seed, steps)
    if second:
        ix = np.where(v > 1)[0]
        q2, v2 = arm.ik(xyz[ix], arm.alt, steps)
        use = v2 < v[ix]
        q[ix[use]] = q2[use]
        v[ix[use]] = v2[use]
    p, u = arm.fk(q)
    err = np.linalg.norm(p - xyz, axis=1)
    ang = np.rad2deg(np.arccos(np.clip(u @ arm.goal, -1, 1)))
    ok = (err <= 0.005) & (ang <= 5.0) & (q >= arm.lo).all(1) & (q <= arm.hi).all(1)
    return (
        q.reshape(-1, 2, 7),
        ok.reshape(-1, 2).all(1),
        err.reshape(-1, 2).max(1) * 1e3,
        ang.reshape(-1, 2).max(1),
    )


def captures(arm, deltas, qs):
    # Correct each of the two poses from its OWN nominal solution.
    ids = np.repeat(np.arange(N), len(deltas))
    ok = np.zeros(len(ids), bool)
    for start in range(0, len(ids), 1200):
        k = np.arange(start, min(len(ids), start + 1200))
        ok[k] = path(
            arm, GRID[ids[k]] + deltas[k % len(deltas)], qs[ids[k]].reshape(-1, 7), 30
        )[1]
    return ok.reshape(N, -1)


def main():
    OUT.mkdir(exist_ok=True)
    info = inspect()
    print(info["sha"], len(i), flush=True)
    rng = np.random.default_rng(SEED)
    # 32 independent uniform directions per end of a job, same directions reused across policies and grid.
    dirs = rng.normal(size=(2, 32, 3))
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    probes = np.r_[np.eye(3), -np.eye(3)] * 0.020
    arms = [Arm("l"), Arm("r")]
    res = []
    for a in arms:
        qs, ok, pe, ae = path(a, GRID, a.ready, 65, True)
        print(a.side, "nominal", ok.sum(), flush=True)
        probe = captures(a, probes, qs)
        trials = []
        for mm in (10, 20, 30):
            trials.append(
                captures(a, dirs.reshape(-1, 3) * mm / 1000, qs).reshape(N, 2, -1)
            )
            print("test", a.side, mm, flush=True)
        res.append((qs, ok, pe, ae, probe, np.stack(trials)))
    q, ok, pe, ae, probe, test = [np.stack(s) for s in zip(*res)]
    np.savez_compressed(
        OUT / "ik.npz",
        q=q,
        ok=ok,
        pe=pe,
        ae=ae,
        probe=probe,
        test=test,
        dirs=dirs,
        grid=GRID,
    )
    return evaluate(q, ok, pe, ae, probe, test, dirs, info)


def evaluate(q, ok, pe, ae, probe, test, dirs, info):
    write(
        "locations.csv",
        [
            "id",
            "x_mm",
            "y_mm",
            "z_mm",
            "arm",
            "both_poses",
            "max_pos_mm",
            "max_axis_deg",
            "probes_6",
            "source_20",
            "goal_20",
        ],
        (
            [
                k,
                *np.rint(GRID[k] * 1000).astype(int),
                "LR"[a],
                int(ok[a, k]),
                round(pe[a, k], 5),
                round(ae[a, k], 5),
                int(probe[a, k].sum()),
                int(test[a, 1, k, 0].sum()),
                int(test[a, 1, k, 1].sum()),
            ]
            for k in range(N)
            for a in range(2)
        ),
    )
    feasible = ok[:, i] & ok[:, j]
    mid = (GRID[i, 1] < 0).astype(int)
    shoulder = np.stack([a.t[0] for a in [Arm("l"), Arm("r")]])
    dist = np.linalg.norm(GRID[None] - shoulder[:, None], axis=2)
    near = np.argmin(dist[:, i] + dist[:, j], axis=0)
    ready = np.stack([a.ready for a in [Arm("l"), Arm("r")]])
    grab = q[:, :, 0]
    above = q[:, :, 1]
    norm = lambda x: np.abs(x).sum(-1)
    via = norm(above - ready[:, None]) + 2 * norm(grab - above)
    length = via[:, i] + via[:, j] + norm(above[:, i] - above[:, j])
    simple = np.argmin(np.where(feasible, length, np.inf), axis=0)

    def choose(m):
        r = probe[:, :, :] if m == 6 else probe[:, :, [0, 1, 3, 4]]
        k = r.sum(-1)
        score = k[:, i] * k[:, j]
        # Lexicographic ordering: hard feasibility, robustness proxy, shortest joint variation.
        ranked = np.where(feasible, score, -1)
        return np.argmin(np.where(ranked == ranked.max(0), length, np.inf), axis=0)

    methods = {
        "source": mid,
        "distance": near,
        "nominal": simple,
        "planar": choose(4),
        "spatial": choose(6),
    }
    ids = np.arange(len(i))
    mask = feasible.any(0)
    both = feasible.all(0)
    info["points"] = [
        int(t.sum()) for t in [ok[0], ok[1], ok.any(0), ok.all(0), ~ok.any(0)]
    ]
    info["jobs"] = [
        int(t.sum())
        for t in [
            np.ones(len(i)),
            mask,
            both,
            feasible[0] & ~both,
            feasible[1] & ~both,
            ~mask,
        ]
    ]
    perf = {}
    per = []
    for level, mm in enumerate([0, 10, 20, 30]):
        good = np.repeat(feasible[:, :, None], 32, axis=2)
        if level:
            for a in range(2):
                good[a] &= test[a, level - 1, i, 0] & test[a, level - 1, j, 1]
        perf[mm] = {}
        for name, arm in methods.items():
            v = good[arm, ids].sum(1)
            avail = feasible[arm, ids]
            delta = length[arm, ids]
            perf[mm][name] = dict(
                count=int(v.sum()),
                n=len(v) * 32,
                rate=float(v.mean() / 32),
                conditional=float(v[mask].mean() / 32),
                shared=float(v[both].mean() / 32),
                joint=float(delta[avail].mean()),
                shared_joint=float(delta[both].mean()),
                left=int((avail & (arm == 0)).sum()),
            )
            if mm == 20:
                per.append(v)
    per = np.stack(per)
    gain = per[-1] - per[2]
    info["policies"] = perf
    info["paired"] = {
        key: int(v.sum())
        for key, v in dict(
            changed=(methods["nominal"] != methods["spatial"]) & mask,
            improved=gain > 0,
            worse=gain < 0,
            equal=(gain == 0) & mask,
            net=gain,
        ).items()
    }
    info["coverage_by_x"] = [
        [
            int(x),
            int(np.sum((np.abs(GRID[:, 0] - x / 1000) < 1e-6) & ok.any(0))),
            int(np.sum((np.abs(GRID[:, 0] - x / 1000) < 1e-6) & ok.all(0))),
        ]
        for x in X
    ]
    write(
        "jobs.csv",
        ["from", "to", "can_L", "can_R", "length_L_rad", "length_R_rad"]
        + [f"{name}_{v}" for name in methods for v in ("arm", "passed_of_32_at20")],
        (
            [
                i[k],
                j[k],
                int(feasible[0, k]),
                int(feasible[1, k]),
                *[round(length[a, k], 5) if feasible[a, k] else "" for a in range(2)],
                *[
                    item
                    for t, arm in enumerate(methods.values())
                    for item in (
                        "LR"[arm[k]] if feasible[arm[k], k] else "-",
                        per[t, k],
                    )
                ],
            ]
            for k in range(len(i))
        ),
    )
    # Summaries by distance to the body's midline and whether crossing that line.
    group = {}
    for name, sub in {
        "cross": GRID[i, 1] * GRID[j, 1] < 0,
        "same": GRID[i, 1] * GRID[j, 1] > 0,
        "axis": GRID[i, 1] * GRID[j, 1] == 0,
        "both": both,
        "one": mask & ~both,
    }.items():
        group[name] = [
            int(sub.sum()),
            *[round(100 * v[sub].mean() / 32, 4) for v in per],
        ]
    info["groups"] = group
    (OUT / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info["points"], info["jobs"], info["paired"], group)
    for mm, row in perf.items():
        print(
            mm,
            [
                (m, round(u["rate"] * 100, 3), round(u["joint"], 3))
                for m, u in row.items()
            ],
        )


if __name__ == "__main__":
    main()
