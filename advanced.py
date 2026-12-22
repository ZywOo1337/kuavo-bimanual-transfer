"""Additional offline experiments with the same task generator and arm kinematics."""

from run import *

F = np.load(OUT / "ik.npz")
ids = np.flatnonzero(F["ok"].all(0))
hq = F["q"][:, ids]
r = F["probe"][:, ids].all(0).sum(1)
H = GRID[ids]


def sites(seed=168312):
    P = np.random.default_rng(seed).uniform(
        [0.26, -0.36, 0.09], [0.62, 0.36, 0.09], (400, 3)
    )
    q = []
    ok = []
    for side in "lr":
        a = Arm(side)
        x, y, _, _ = path(a, P, a.ready, 65, True)
        q.append(x)
        ok.append(y)
    return P, np.array(q), np.array(ok)


def way(a, start, end, mode, midheight=0.18, n=81):
    if not mode:
        wh = np.linspace(0, 1, n)[None, :, None]
        return (1 - wh) * start[:, None] + wh * end[:, None], np.ones(len(start), bool)
    mid, val = a.ik(midheight, (start + end) * 0.5, 65)
    u, _ = way(a, start, mid, 0, n=n // 2 + 1)
    v, _ = way(a, mid, end, 0, n=n // 2 + 1)
    return np.concatenate([u, v[:, 1:]], axis=1), val <= 1


def segments(P, Q, ok, store=False):
    data = np.full((2, 2, len(P), 8, 6), np.nan)
    for k, side in enumerate("lr"):
        a = Arm(side)
        u, v = np.array(list(product(np.flatnonzero(ok[k]), range(8)))).T
        for mode in [0, 1]:
            for chunk in range(0, len(u), 80):
                i, j = u[chunk : chunk + 80], v[chunk : chunk + 80]
                x = Q[k, i, 1]
                y = hq[k, j, 1]
                mid = (P[i] + H[j]) * 0.5
                mid[:, 2] = 0.18
                seq, valid = way(a, x, y, mode, mid)
                p, axis = a.fk(seq.reshape(-1, 7))
                ang = np.degrees(np.arccos(np.clip(axis @ a.goal, -1, 1))).reshape(
                    -1, 81
                )
                low = p[:, 2].reshape(-1, 81).min(1)
                l1 = lambda v: np.abs(v).sum(-1)
                cost = (
                    l1(x - a.ready)
                    + l1(y - a.ready)
                    + 2 * (l1(x - Q[k, i, 0]) + l1(y - hq[k, j, 0]))
                    + l1(np.diff(seq, axis=1)).sum(-1)
                )
                data[k, mode, i, j] = np.c_[
                    low * 1000,
                    ang.max(1),
                    cost,
                    valid,
                    np.linalg.norm(np.diff(p.reshape(-1, 81, 3), axis=1), axis=2).sum(1)
                    * 1e3,
                    np.degrees(np.minimum(seq - a.lo, a.hi - seq).min((1, 2))),
                ]
    if store:
        np.savez_compressed(OUT / "segments_extra.npz", P=P, Q=Q, ok=ok, metrics=data)
    return data


def calc(seed, full):
    P, Q, ok = sites(seed)
    M = segments(P, Q, ok, full)
    # L/R endpoints always in that order. Reverse tasks mirror the trajectory and metrics.
    il, ir = np.where(
        (ok[0] & ~ok[1])[:, None]
        & (ok[1] & ~ok[0])[None, :]
        & (np.linalg.norm(P[:, None] - P[None], axis=-1) >= 0.12)
    )
    eligible = (
        np.minimum(*[np.linalg.norm(P[z, None] - H[None], axis=-1) for z in (il, ir)])
        * 1000
    )
    L, R = M[0][:, il], M[1][:, ir]
    A = L[[0, 1, 0, 1]]
    B = R[[0, 1, 1, 0]]
    Z = np.minimum(A[..., 0], B[..., 0])
    T = np.maximum(A[..., 1], B[..., 1])
    C = A[..., 2] + B[..., 2]
    J = np.minimum(A[..., 5], B[..., 5])
    dist = A[..., 4] + B[..., 4]
    valid = (A[..., 3] * B[..., 3]) > 0

    def mask(z=120, t=15, e=80, margin=0):
        return valid & (Z >= z) & (T <= t) & (eligible >= e) & (J >= margin - 1e-7)

    def pick(m, scheme="joint"):
        q = np.where(m, r, -1).max((0, 2))
        if scheme == "cascade":
            m = m.copy()
            m[1:, m[0].any(1), :] = False
            q = np.where(m, r, -1).max((0, 2))
        keep = (m & (r == q[:, None])) if scheme != "cost" else m
        sel = (
            np.where(keep, C[: len(m)], np.inf)
            .transpose(1, 0, 2)
            .reshape(len(il), -1)
            .argmin(1)
        )
        idx = sel // 8, np.arange(len(il)), sel % 8
        return np.c_[
            q >= 0,
            idx[0],
            ids[idx[2]],
            r[idx[2]],
            C[idx],
            Z[idx],
            T[idx],
            J[idx],
            dist[idx],
        ]

    def avg(a, c):
        return a[a[:, 0] > 0, c].mean()

    def comp(X, Y):
        k = (X[:, 0] * Y[:, 0]) > 0
        return [
            2 * int(X[:, 0].sum()),
            2 * int(Y[:, 0].sum()),
            X[k, 4].mean(),
            Y[k, 4].mean(),
            100 * (1 - Y[k, 4].mean() / X[k, 4].mean()),
            X[k, 3].mean(),
            Y[k, 3].mean(),
        ]

    m = mask()
    base = pick(m[:2], "cascade")
    primary = pick(m[:2])
    mix = pick(m)
    if full:
        assert np.isclose(avg(primary, 4), 33.78143714874669)
        assert np.isclose(avg(base, 4), 35.83470334177728)
        np.savez_compressed(
            OUT / "extra.npz",
            il=il,
            ir=ir,
            base=base,
            primary=primary,
            mix=mix,
            eligible=eligible,
            Z=Z,
            T=T,
            C=C,
            J=J,
            dist=dist,
            valid=valid,
        )
        head = [
            "valid",
            "mode",
            "site",
            "score",
            "rad",
            "low",
            "tilt",
            "margin",
            "length",
        ]
        write(
            "mixed.csv",
            ["left", "right"]
            + [s + "_" + c for s in ("cascade", "joint", "mix") for c in head],
            (
                [
                    il[j],
                    ir[j],
                    *[
                        e
                        for t in (base, primary, mix)
                        for e in (t[j] if t[j, 0] else [0] + [""] * 8)
                    ],
                ]
                for j in range(len(il))
            ),
        )
        summary = []
        for z, t, e, j in (
            [
                (z, t, 80, 0)
                for z in range(110, 151, 5)
                for t in (5, 7.5, 10, 12.5, 15, 17.5, 20)
            ]
            + [(120, 15, e, 0) for e in range(20, 201, 10) if e != 80]
            + [(120, 15, 80, v) for v in [0.01, 0.1, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]]
        ):
            a = mask(z, t, e, j)
            x = pick(a[:2])
            y = pick(a)
            if x[:, 0].sum() > 0:
                summary.append([z, t, e, j, *comp(x, y), avg(x, 8), avg(y, 8)])
            else:
                summary.append([z, t, e, j, 0, int(2 * y[:, 0].sum()), *[""] * 7])
        write(
            "constraints.csv",
            [
                "height",
                "tilt",
                "spacing",
                "joint_margin",
                "n",
                "nm",
                "rad",
                "radm",
                "gain",
                "score",
                "scorem",
                "mm",
                "mmm",
            ],
            summary,
        )
        rows = []
        # Compute the best of each single station once, then enumerate all open subsets.
        for pattern in range(1, 256):
            ind = (pattern >> np.arange(8)) % 2 > 0
            x = pick(m[:2] & ind)
            rows.append(
                [
                    pattern,
                    int(ind.sum()),
                    " ".join(map(str, ids[ind])),
                    int(2 * x[:, 0].sum()),
                    avg(x, 3),
                    avg(x, 4),
                    avg(x, 5),
                    int(2 * ((x[:, 0] > 0) & (x[:, 5] < 125)).sum()),
                ]
            )
        write(
            "subsets.csv",
            ["pattern", "k", "sites", "n", "mean_score", "rad", "z", "below125"],
            rows,
        )
    vals = [
        seed,
        int(ok[0].sum()),
        int(ok[1].sum()),
        int(ok.all(0).sum()),
        len(il) * 2,
        *comp(base, primary),
        *comp(primary, mix),
        int(2 * (mix[:, 0] * (mix[:, 1] > 1)).sum()),
    ]
    print(vals, flush=True)
    return vals


if __name__ == "__main__":
    S = [calc(seed, seed == 168312) for seed in [168312, 72496, *range(38001, 38011)]]
    write(
        "seeds.csv",
        ["seed", "L", "R", "shared", "tasks"]
        + [
            a + b
            for a in ["cascade_vs_joint_", "joint_vs_mix_"]
            for b in ["n0", "n1", "C0", "C1", "drop", "S0", "S1"]
        ]
        + ["multi"],
        S,
    )
