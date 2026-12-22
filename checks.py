"""Independent numerical and combinatorial checks, including all 28 pairs of free stations."""

from run import *
from itertools import combinations
from xml.etree import ElementTree as ET


def fresh_fk(a, q):
    # Deliberately separate scalar chain multiplication (not the vectorized Rodrigues function).
    t = np.eye(4)
    for k, x in enumerate(a.t):
        b = np.eye(4)
        b[:3, 3] = x
        if k < 7:
            u = int(a.axis[k].argmax())
            v = (u + 1) % 3
            w = (u + 2) % 3
            b[v, v] = b[w, w] = np.cos(q[k])
            b[v, w] = -np.sin(q[k])
            b[w, v] = np.sin(q[k])
        t = t @ b
    return t[:3, 3], -t[:3, 2]


def check():
    f = np.load(OUT / "ik.npz")
    ok = f["ok"]
    q = f["q"]
    pr = f["probe"]
    shared = np.flatnonzero(ok.all(0))
    assert np.allclose(GRID, f["grid"])
    amps = []
    extra = []
    for ai, side in enumerate("lr"):
        a = Arm(side)
        err = []
        for k in range(N):
            for h in range(2):
                p, u = fresh_fk(a, q[ai, k, h])
                pp, uu = a.fk(q[ai, k, h])
                err.append(max(np.abs(p - pp).max(), np.abs(u - uu).max()))
                assert np.all((q[ai, k, h] >= a.lo) & (q[ai, k, h] <= a.hi))
                if ok[ai, k]:
                    assert (
                        np.linalg.norm(p - GRID[k] - [0, 0, h * 0.06]) <= 0.005 + 1e-10
                    )
                    assert u @ a.goal >= np.cos(np.deg2rad(5)) - 1e-10
        amps.append(max(err))
        assert max(err) < 1e-10
        # Additional starts and extended budget. Form union per pose, not an assertion of completeness.
        xy = np.repeat(GRID, 2, axis=0)
        xy[1::2, 2] += 0.06
        have = np.repeat(ok[ai], 2)
        mode = np.random.default_rng(41419)
        for seed in [a.ready, a.alt, *mode.uniform(a.lo, a.hi, size=(4, 7))]:
            _, v = a.ik(xy, seed, 120)
            have |= v <= 1
        extra.append(have.reshape(-1, 2).all(1))
    extra = np.stack(extra)
    print("additional", extra.sum(1), extra.all(0).sum(), extra.any(0).sum())
    direct = (ok[:, i] & ok[:, j]).any(0)
    valid = ~direct & ok[:, i].any(0) & ok[:, j].any(0)
    s = i[valid]
    g = j[valid]
    side = ok[:, s].argmax(0)
    n = len(s)
    assert len(np.unique(np.c_[i, j], axis=0)) == len(i)
    hd = np.random.default_rng(SEED + 71).normal(size=(32, 3))
    hd /= np.linalg.norm(hd, axis=1, keepdims=True)
    key = hashlib.sha256(q.tobytes() + hd.tobytes()).hexdigest()[:12]
    t = np.load(OUT / ("handoff_" + key + ".npz"))["tests"]
    # Probe table and pairs are evaluated with the original 32 directions and 3 new independent batches of 32.
    station = pr[:, shared, :].all(0).sum(1)

    def norm(x):
        return np.abs(x).sum(-1)

    costs = np.zeros((n, len(shared)))
    eligible = np.zeros((n, len(shared)), bool)
    for x, m in enumerate(shared):
        for a in [0, 1]:
            ready = Arm("lr"[a]).ready
            ends = np.where(side == a, s, g)

            def v(k):
                return norm(q[a, k, 1] - ready) + 2 * norm(q[a, k, 1] - q[a, k, 0])

            costs[:, x] += v(ends) + v(m) + norm(q[a, ends, 1] - q[a, m, 1])
        eligible[:, x] = np.all(
            [np.linalg.norm(GRID[k] - GRID[m], axis=1) >= 0.08 - 1e-8 for k in (s, g)],
            axis=0,
        )
    center = np.linalg.norm(GRID[shared] - np.array([0.42, 0, 0.09]), axis=1).round(5)
    names = [
        "shortest",
        "nearest",
        "robust",
        "table_mid",
        "planar",
        "dense",
        "nearest_cost",
    ]
    planar = pr[:, shared, :].all(0)[:, [0, 1, 3, 4]].sum(1)
    mid = np.linalg.norm(GRID[shared] - np.array([0.44, 0, 0.09]), axis=1).round(6)
    corners = np.array(list(product([-1, 1], repeat=3))) * (0.02 / np.sqrt(3))
    dense = station + np.stack(
        [captures(Arm(h), corners, q[k])[shared] for k, h in enumerate("lr")]
    ).all(0).sum(1)
    write(
        "probe_scores.csv",
        ["id", "four", "six", "fourteen"],
        zip(shared, planar, station, dense),
    )
    table = []
    repeat = []
    allruns = []
    for rep in range(4):
        if rep == 0:
            ends = f["test"][side, 1, s, 0] & f["test"][1 - side, 1, g, 1]
            ho = t[1, :, shared].all(1)
        else:
            rng = np.random.default_rng(900 + rep)
            dirs = rng.normal(size=(3, 32, 3))
            dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

            def sub(a, shift, ids):
                # Use nominal cached IK as seeds for nearby perturbed poses.
                pts = GRID[ids, None, :] + 0.02 * shift[None, :, :]
                zz = np.repeat(q[a, ids], 32, axis=0).reshape(-1, 7)
                return path(Arm("lr"[a]), pts.reshape(-1, 3), zz, 30)[1].reshape(-1, 32)

            ends = np.zeros((n, 32), bool)
            for a in range(2):
                ids = np.flatnonzero(ok[a])
                look = np.full(N, -1)
                look[ids] = np.arange(len(ids))
                x = side == a
                look2 = np.flatnonzero(ok[1 - a])
                idx2 = np.full(N, -1)
                idx2[look2] = np.arange(len(look2))
                ends[x] = (
                    sub(a, dirs[0], ids)[look[s[x]]]
                    & sub(1 - a, dirs[1], look2)[idx2[g[x]]]
                )
            ho = sub(0, dirs[2], shared) & sub(1, dirs[2], shared)
        joint = ends.astype(int) @ ho.T.astype(int)
        matrix = []
        for a, b in combinations(range(len(shared)), 2):
            av = eligible[:, [a, b]]
            scores = station[[a, b]]
            cost = costs[:, [a, b]]
            both = av.all(1)
            have = av.any(1)
            choices = [
                np.where(av, cost, np.inf).argmin(1),
                np.where(av, center[[a, b]], np.inf).argmin(1),
                np.where(av, cost - 1000 * scores, np.inf).argmin(1),
            ]
            choices.extend(
                [
                    np.where(av, mid[[a, b]], np.inf).argmin(1),
                    np.where(av, cost - 1000 * planar[[a, b]], np.inf).argmin(1),
                    np.where(av, cost - 1000 * dense[[a, b]], np.inf).argmin(1),
                    np.where(av, cost + 1000 * (center[[a, b]] * 1000), np.inf).argmin(
                        1
                    ),
                ]
            )
            row = [shared[a], shared[b], int(have.sum())]
            for choice in choices:
                idx = np.where(choice == 0, a, b)
                row.append(int((joint[np.arange(n), idx] * have).sum()))
            matrix.append(row)
            if rep == 0:
                table.append(row)
        mat = np.array(matrix)
        v = mat[:, 3:] / (32 * n)
        repeat.append(
            [
                rep,
                *v.mean(0),
                *((v[:, 2, None] - v[:, :2]) > 0).sum(0),
                *((v[:, 2, None] - v[:, :2]) < 0).sum(0),
            ]
        )
        allruns.extend([[rep, *r] for r in matrix])
        print("repeat", repeat[-1], flush=True)
    write("pairs.csv", ["batch", "site_a", "site_b", "nominal", *names], allruns)
    write(
        "batches.csv",
        ["batch", *names, "beats_short", "beats_near", "loses_short", "loses_near"],
        repeat,
    )
    aggr = np.array(allruns).reshape(4, -1, 4 + len(names))[:, :, 4:]
    print(np.round(100 * aggr.mean((0, 1)) / (n * 32), 4))
    write(
        "overall.csv",
        [
            "policy",
            "passed",
            "total",
            "rate",
            "better_vs_shortest",
            "worse_vs_shortest",
        ],
        (
            [
                x,
                int(aggr[:, :, k].sum()),
                int(aggr.shape[0] * aggr.shape[1] * n * 32),
                float(aggr[:, :, k].mean() / (n * 32)),
                int(np.sum(aggr[:, :, k].sum(0) > aggr[:, :, 0].sum(0))),
                int(np.sum(aggr[:, :, k].sum(0) < aggr[:, :, 0].sum(0))),
            ]
            for k, x in enumerate(names)
        ),
    )
    ext = dict(
        points=extra.sum(1).tolist(),
        union=int(extra.any(0).sum()),
        intersection=int(extra.all(0).sum()),
        direct=int((extra[:, i] & extra[:, j]).any(0).sum()),
        fk=float(max(amps)),
        replicates=np.array(repeat).tolist(),
    )
    (OUT / "checks.json").write_text(json.dumps(ext, indent=2), encoding="utf-8")


if __name__ == "__main__":
    check()
