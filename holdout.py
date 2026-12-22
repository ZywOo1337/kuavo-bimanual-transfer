"""Fresh continuous source/destination sites. The original support set and 180 mm height stay fixed."""

from run import *


def experiment(seed, prefix):
    def save(name, header, rows):
        write(prefix + name, header, rows)

    model = np.load(OUT / "ik.npz")
    hid = np.flatnonzero(model["ok"].all(0))
    H = GRID[hid]
    qh = model["q"][:, hid, 1]
    score = model["probe"][:, hid].all(0).sum(-1)
    m = len(hid)
    rng = np.random.default_rng(seed)
    P = rng.uniform([0.26, -0.36, 0.09], [0.62, 0.36, 0.09], size=(400, 3))
    # All ordered combinations of these held-out sites, with minimum separation enforced.
    Q = []
    OK = []
    for side in "lr":
        a = Arm(side)
        q, ok, _, _ = path(a, P, a.ready, 65, True)
        Q.append(q)
        OK.append(ok)
    Q = np.stack(Q)
    OK = np.stack(OK)
    i, j = np.where(np.linalg.norm(P[:, None] - P[None, :], axis=-1) >= 0.12)
    cross = (OK[:, i].any(0) & OK[:, j].any(0)) & ~(OK[:, i] & OK[:, j]).any(0)
    s = i[cross]
    g = j[cross]
    ids = np.arange(len(s))
    t = OK[:, s].argmax(0)
    print(len(i), len(s), OK.sum(1), flush=True)
    lo = np.full((2, 2, len(P), m), np.nan)
    angle = lo.copy()
    cost = lo.copy()
    for k, side in enumerate("lr"):
        a = Arm(side)
        u, v = np.array(list(product(np.flatnonzero(OK[k]), range(m)))).T
        x = Q[k, u, 1]
        y = qh[k, v]
        mid = (P[u] + H[v]) * 0.5
        mid[:, 2] = 0.18
        z, err = a.ik(mid, 0.5 * (x + y), 65)
        for mode in (0, 1):
            for first in range(0, len(x), 80):
                r = np.arange(first, min(first + 80, len(x)))
                way = [x[r], z[r], y[r]] if mode else [x[r], y[r]]
                a1 = np.linspace(0, 1, 41 if mode else 81)[None, :, None]
                seq = np.concatenate(
                    [
                        ((1 - a1) * w[:, None] + a1 * e[:, None])[:, 1 if p else 0 :]
                        for p, (w, e) in enumerate(zip(way, way[1:]))
                    ],
                    axis=1,
                )
                points, axes = a.fk(seq.reshape(-1, 7))
                low = points[:, 2].reshape(-1, 81).min(1)
                if mode:
                    low[err[r] > 1] = -np.inf
                lo[mode, k, u[r], v[r]] = low
                angle[mode, k, u[r], v[r]] = (
                    np.degrees(np.arccos(np.clip(axes @ a.goal, -1, 1)))
                    .reshape(-1, 81)
                    .max(1)
                )
                l1 = lambda b: np.abs(b).sum(-1)
                cost[mode, k, u[r], v[r]] = (
                    l1(x[r] - a.ready)
                    + l1(y[r] - a.ready)
                    + 2
                    * (
                        l1(x[r] - Q[k, u[r], 0])
                        + l1(y[r] - model["q"][k, hid[v[r]], 0])
                    )
                    + l1(np.diff(seq, axis=1)).sum(-1)
                )
    elig = np.all(
        [np.linalg.norm(P[p, None] - H[None, :], axis=2) >= 0.08 for p in (s, g)],
        axis=0,
    )
    empty = ~elig.any(1)
    z0 = np.minimum(lo[:, t, s], lo[:, 1 - t, g])
    rot = np.maximum(angle[:, t, s], angle[:, 1 - t, g])
    jcost = cost[:, t, s] + cost[:, 1 - t, g]
    assert not np.isnan(z0).any()

    def pick(mask, mode=0):
        best = np.where(mask, score, -1).max(1)
        return np.where(mask & (score == best[:, None]), jcost[mode], np.inf).argmin(1)

    base = pick(elig)
    ok = (z0 >= 0.12) & (rot <= 15) & elig
    f0 = ok[0, ids, base]
    f1 = ok[0].any(1)
    f2 = f1 | ok[1].any(1)
    e1 = pick(ok[0])
    e2 = pick(ok[1], 1)
    e = np.where(f0, base, np.where(f1, e1, e2))
    mode = (~f1).astype(int)
    C0 = jcost[0, ids, base]
    C1 = jcost[mode, ids, e]
    stats = dict(
        n=len(P),
        jobs=len(i),
        single=int((OK[:, i] & OK[:, j]).any(0).sum()),
        cross=len(s),
        empty=int(empty.sum()),
        base=int(f0.sum()),
        resite=int(f1.sum()),
        refined=int(f2.sum()),
        defer=int((~f2).sum()),
        cost0=float(C0[f2].mean()),
        cost1=float(C1[f2].mean()),
        above=round(float(np.min(z0[mode[f2], ids[f2], e[f2]]) * 1000), 4),
    )
    stats.update(
        same_via=int((ok[0, ids, base] | ok[1, ids, base]).sum()),
        only_midpoint=int(ok[1].any(1).sum()),
        either=int(elig.any(1).sum()),
        zero_height=int((~empty & (z0[0, ids, base] < 0.12)).sum()),
        zero_tilt=int((~empty & (rot[0, ids, base] > 15)).sum()),
        near_limit=int((f2 & (z0[mode, ids, e] < 0.125)).sum()),
    )
    for mm in (110, 120, 130, 140):
        test = (z0 >= mm / 1000) & (rot <= 15) & elig
        stats["z" + str(mm)] = [
            int(test[0, ids, base].sum()),
            int(test[0].any(1).sum()),
            int(test.any((0, 2)).sum()),
        ]
    mp = pick(ok[1], 1)
    common = f2 & ok[1].any(1)
    stats.update(
        cascade_common=float(C1[common].mean()),
        only_mid_common=float(jcost[1, ids, mp][common].mean()),
        common=int(common.sum()),
    )

    # Pareto check: compare both path families before committing to one.
    def select_joint(threshold):
        allow = elig & (z0 >= threshold) & (rot <= 15)
        quality = np.where(allow, score, -1)
        top = quality.max(axis=(0, 2))
        tie = allow & (score == top[:, None])
        values = np.where(tie, jcost, np.inf)
        best = values.transpose(1, 0, 2).reshape(len(s), -1).argmin(1)
        mm = best // m
        hh = best % m
        return top, mm, hh, jcost[mm, ids, hh]

    top, best_mode, best_h, C2 = select_joint(0.12)
    assert np.array_equal(top >= 0, f2)
    assert np.all(
        C2[common]
        <= jcost[1, ids, mp][common] + 1e-8 + (score[mp][common] < top[common]) * 1000
    )
    stats.update(
        joint_common=float(C2[common].mean()),
        joint_all=float(C2[f2].mean()),
        joint_mean_score=float(top[f2].mean()),
        cascade_mean_score=float(score[e][f2].mean()),
        mid_score=float(score[mp][common].mean()),
        joint_common_score=float(top[common].mean()),
        joint_mid=int((f2 & (best_mode == 1)).sum()),
        joint_direct=int((f2 & (best_mode == 0)).sum()),
        joint_low=int((f2 & (z0[best_mode, ids, best_h] < 0.125)).sum()),
    )
    save(
        "joint_choice.csv",
        ["from", "to", "mode", "site", "score", "min_z_mm", "max_deg", "joint_rad"],
        (
            [
                s[k],
                g[k],
                int(best_mode[k]),
                hid[best_h[k]],
                top[k],
                z0[best_mode[k], k, best_h[k]] * 1000,
                rot[best_mode[k], k, best_h[k]],
                C2[k],
            ]
            for k in np.where(f2)[0]
        ),
    )
    cascade_site, cascade_mode = e, mode
    e, mode = best_h, best_mode
    # Challenge check with the same points: remove the geometry's most central station.
    dropout = []
    for site in [None, *hid]:
        aok = ok.copy()
        if site is not None:
            aok[:, :, hid == site] = False
        selected = aok.any(axis=(0, 2))
        maxscore = np.where(aok, score, -1).max(axis=(0, 2))
        jj = np.where(aok & (score == maxscore[:, None]), jcost, np.inf).min(
            axis=(0, 2)
        )
        cg = np.where(
            aok[0].any(1), jcost[0, ids, pick(aok[0])], jcost[1, ids, pick(aok[1], 1)]
        )
        minc = np.where(aok, jcost, np.inf).min(axis=(0, 2))
        sel = (
            np.where(aok, jcost, np.inf)
            .transpose(1, 0, 2)
            .reshape(len(s), -1)
            .argmin(1)
        )
        minscore = score[sel % m]
        dropout.append(
            [
                "all" if site is None else site,
                int(selected.sum()),
                np.mean(cg[selected]),
                np.mean(jj[selected]),
                np.mean(minc[selected]),
                np.mean(maxscore[selected]),
                np.mean(minscore[selected]),
            ]
        )
    save(
        "station_removal.csv",
        [
            "remove",
            "pass",
            "cascade_rad",
            "joint_rad",
            "mincost_rad",
            "joint_score",
            "mincost_score",
        ],
        dropout,
    )
    # Independent denser check of selected elevated segments, same plan, no replanning.
    Z = np.full(n := len(s), np.inf)
    A = np.zeros(n)
    for arm, side in enumerate("lr"):
        a = Arm(side)
        p = np.where(t == arm, s, g)
        for style in (0, 1):
            mask = np.where(f2 & (mode == style))[0]
            pairs, inv = np.unique(np.c_[p[mask], e[mask]], axis=0, return_inverse=True)
            u, v = pairs.T
            x = Q[arm, u, 1]
            y = qh[arm, v]
            if style:
                goal = (P[u] + H[v]) * 0.5
                goal[:, 2] = 0.18
                z, err = a.ik(goal, 0.5 * (x + y), 65)
                assert (err <= 1).all()
            mins = []
            maxs = []
            for j0 in range(0, len(x), 20):
                k = slice(j0, j0 + 20)
                way = [x[k], z[k], y[k]] if style else [x[k], y[k]]
                alpha = np.linspace(0, 1, 201 if style else 401)[None, :, None]
                seq = np.concatenate(
                    [
                        ((1 - alpha) * w[:, None] + alpha * end[:, None])[
                            :, 1 if ii else 0 :
                        ]
                        for ii, (w, end) in enumerate(zip(way, way[1:]))
                    ],
                    axis=1,
                )
                points, axes = a.fk(seq.reshape(-1, 7))
                mins.extend(points[:, 2].reshape(-1, 401).min(1))
                maxs.extend(
                    np.degrees(np.arccos(np.clip(axes @ a.goal, -1, 1)))
                    .reshape(-1, 401)
                    .max(1)
                )
            Z[mask] = np.minimum(Z[mask], np.array(mins)[inv])
            A[mask] = np.maximum(A[mask], np.array(maxs)[inv])
    stats["dense401"] = int((f2 & (Z >= 0.12) & (A <= 15)).sum())
    stats["min401"] = float(Z[f2].min() * 1000)
    stats["max401"] = float(A[f2].max())
    save(
        "audit401.csv",
        ["from", "to", "min_mm", "peak_deg", "passes"],
        (
            [
                s[k],
                g[k],
                round(Z[k] * 1000, 8),
                round(A[k], 8),
                int(Z[k] >= 0.12 and A[k] <= 15),
            ]
            for k in np.flatnonzero(f2)
        ),
    )
    e, mode = cascade_site, cascade_mode
    stats.update(
        seed=seed,
        delta_cost_pct=float(100 * (1 - C2[f2].mean() / C1[f2].mean())),
        delta_over_mid_pct=float(
            100 * (1 - C2[common].mean() / jcost[1, ids, mp][common].mean())
        ),
        less=int(((C2 < C1 - 1e-7) & f2).sum()),
        more=int(((C2 > C1 + 1e-7) & f2).sum()),
    )
    print(stats)
    save(
        "holdout_points.csv",
        ["id", "x_m", "y_m", "z_m", "L", "R"],
        ([k, *P[k], int(OK[0, k]), int(OK[1, k])] for k in range(len(P))),
    )
    save(
        "holdout_jobs.csv",
        [
            "source",
            "target",
            "original",
            "method",
            "selected",
            "low_before_mm",
            "low_after_mm",
            "angle_deg",
            "cost_before_rad",
            "cost_after_rad",
        ],
        (
            [
                s[r],
                g[r],
                hid[base[r]] if not empty[r] else "",
                (
                    "keep"
                    if f0[r]
                    else "resite"
                    if f1[r]
                    else "midpoint"
                    if f2[r]
                    else "defer"
                ),
                hid[e[r]] if f2[r] else "",
                round(z0[0, r, base[r]] * 1000, 4) if not empty[r] else "",
                round(z0[mode[r], r, e[r]] * 1000, 4) if f2[r] else "",
                round(rot[mode[r], r, e[r]], 4) if f2[r] else "",
                round(C0[r], 5) if not empty[r] else "",
                round(C1[r], 5) if f2[r] else "",
            ]
            for r in ids
        ),
    )
    (OUT / (prefix + "holdout.json")).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    experiment(72496, "")
    experiment(168312, "test_")
