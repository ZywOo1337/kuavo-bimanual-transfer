"""Verify tight-limit plans against dense joint trajectories. Keep one copy of mirror tasks."""

from advanced import *


def audit(margin, preference=None):
    f = np.load(OUT / f"reserve_{margin}.npz")
    P = np.load(OUT / "segments_extra.npz")["P"]
    k = f["ms"] >= 0
    q = f["Q"]
    h = f["h"]
    v = np.searchsorted(ids, f["mi"][k])
    style = f["mode"][k]
    if preference is not None:
        d = np.loadtxt(OUT / f"preferred_{preference}.csv", delimiter=",", skiprows=1)
        assert np.array_equal(d[:, :2], np.c_[f["il"][k], f["ir"][k]])
        style = d[:, 3].astype(int)
        v = np.searchsorted(ids, d[:, 2])
    # right arm is traversed in reverse, preserving all three extrema
    low = []
    tilt = []
    limit = []
    cost = []
    for side, s in enumerate("lr"):
        a = Arm(s)
        l = a.lo.copy()
        u = a.hi.copy()
        a.lo += np.deg2rad(margin)
        a.hi -= np.deg2rad(margin)
        position = f[["il", "ir"][side]][k]
        b = np.array([0, 1, 0, 1] if side == 0 else [0, 1, 1, 0])[style]
        ids3, rev = np.unique(np.c_[position, v, b], axis=0, return_inverse=True)
        stats = np.zeros((len(ids3), 4))
        for m in (0, 1):
            r = np.flatnonzero(ids3[:, 2] == m)
            for start in range(0, len(r), 32):
                rows = r[start : start + 32]
                e, j, w = ids3[rows].T
                mid = (P[e] + H[j]) * 0.5
                mid[:, 2] = 0.18
                seq, valid = way(a, q[side, e, 1], h[side, j, 1], m, mid, 401)
                assert valid.all()
                x, ax = a.fk(seq.reshape(-1, 7))
                A = np.rad2deg(np.arccos(np.clip(ax @ a.goal, -1, 1))).reshape(-1, 401)
                Z = x[:, 2].reshape(-1, 401) * 1000
                full = np.concatenate(
                    [
                        np.tile(a.ready, (len(rows), 1, 1)),
                        q[side, e, 1::-1],
                        seq,
                        h[side, j],
                        np.tile(a.ready, (len(rows), 1, 1)),
                    ],
                    axis=1,
                )
                stats[rows] = np.c_[
                    Z.min(1),
                    A.max(1),
                    np.degrees(np.minimum(full - l, u - full)).min((1, 2)),
                    np.abs(np.diff(full, axis=1)).sum((1, 2)),
                ]
        lo, hi, g, c = stats[rev].T
        low.append(lo)
        tilt.append(hi)
        limit.append(g)
        cost.append(c)
    z, t, g, c = np.min(low, 0), np.max(tilt, 0), np.min(limit, 0), np.sum(cost, 0)
    assert np.allclose(c, (f["mc"][k] if preference is None else d[:, 7]), rtol=1e-10)
    assert np.min(g) >= margin - 1e-6
    good = (z >= 120) & (t <= 15)
    write(
        f"dense_{margin}.csv"
        if preference is None
        else f"preferred_dense_{preference}.csv",
        [
            "L",
            "R",
            "mode",
            "site",
            "min_mm",
            "max_deg",
            "joint_margin_deg",
            "rad",
            "dense_pass",
        ],
        zip(f["il"][k], f["ir"][k], style, f["mi"][k], z, t, g, c, good.astype(int)),
    )
    return [
        margin,
        len(z) * 2,
        int(good.sum() * 2),
        z.min(),
        t.max(),
        g.min(),
        np.quantile(z, 0.05),
        np.quantile(t, 0.95),
        int(2 * (z < 125).sum()),
        int(2 * (t > 14).sum()),
    ]


if __name__ == "__main__":
    out = [audit(m) for m in (0, 0.5, 1, 2, 3, 4, 5, 6)]
    write(
        "dense_extra.csv",
        [
            "margin",
            "n",
            "verified",
            "low",
            "peak",
            "gap",
            "z05",
            "t95",
            "h_edge",
            "a_edge",
        ],
        out,
    )
    print(np.round(out, 4))
