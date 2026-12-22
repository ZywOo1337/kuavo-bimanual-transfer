"""Ablation of middle-height correction on nominal elevated transport segments."""

from run import *


def main():
    f = np.load(OUT / "ik.npz")
    ok = f["ok"]
    q = f["q"]
    probe = f["probe"]
    F = np.load(OUT / "flight.npz")
    s, e, a, h, Z, T, E = [
        F[k] for k in ["s", "e", "side", "shared", "z", "tilt", "eligible"]
    ]
    n = len(s)
    idx = np.arange(n)
    b = 1 - a
    r = probe[:, h].all(0).sum(1)
    score = np.zeros_like(Z)

    def step(x):
        return np.abs(x).sum(-1)

    for k, m in enumerate(h):
        for arm, side in enumerate("lr"):
            x = Arm(side)
            u = np.where(a == arm, s, e)
            score[:, k] += (
                step(q[arm, u, 1] - x.ready)
                + step(q[arm, m, 1] - x.ready)
                + step(q[arm, u, 1] - q[arm, m, 1])
                + 2
                * (
                    step(q[arm, u, 1] - q[arm, u, 0])
                    + step(q[arm, m, 1] - q[arm, m, 0])
                )
            )

    def pick(mask):
        best = np.where(mask, r, -1).max(1)
        return np.where(mask & (r == best[:, None]), score, np.inf).argmin(1)

    initial = pick(E)
    valid = E & (Z >= 0.12) & (T <= 15)
    initial_ok = valid[idx, initial]
    results = {}
    for top in [0.15, 0.18, 0.21]:
        key = str(round(top * 1000))
        mid = np.zeros((2, N, N, 7))
        m_ok = np.zeros((2, N, N), bool)
        for arm, side in enumerate("lr"):
            model = Arm(side)
            p, m = np.array(list(product(np.flatnonzero(ok[arm]), h))).T
            goal = (GRID[p] + GRID[m]) * 0.5
            goal[:, 2] = top
            seed = 0.5 * (q[arm, p, 1] + q[arm, m, 1])
            qm, val = model.ik(goal, seed, 65)
            mid[arm, p, m] = qm
            m_ok[arm, p, m] = val <= 1
        stats = []
        for samples in [11, 41]:
            z = np.full((2, N, N), -1.0)
            angle = np.full_like(z, 180.0)
            for arm, side in enumerate("lr"):
                model = Arm(side)
                p, m = np.where(m_ok[arm])
                alpha = np.linspace(0, 1, samples)[None, :, None]
                coords = []
                for start, end in [
                    (q[arm, p, 1], mid[arm, p, m]),
                    (mid[arm, p, m], q[arm, m, 1]),
                ]:
                    coords.append(start[:, None] * (1 - alpha) + end[:, None] * alpha)
                xi = np.concatenate([coords[0], coords[1][:, 1:]], axis=1)
                xyz, u = model.fk(xi.reshape(-1, 7))
                z[arm, p, m] = xyz[:, 2].reshape(len(p), -1).min(1)
                angle[arm, p, m] = (
                    np.rad2deg(np.arccos(np.clip(u @ model.goal, -1, 1)))
                    .reshape(len(p), -1)
                    .max(1)
                )
            H = h[None, :]
            lo = np.minimum(z[a[:, None], s[:, None], H], z[b[:, None], e[:, None], H])
            tilt = np.maximum(
                angle[a[:, None], s[:, None], H], angle[b[:, None], e[:, None], H]
            )
            rr = E & (lo >= 0.12) & (tilt <= 15)
            union = valid | rr
            stats.append(
                dict(
                    n=2 * samples - 1,
                    initial=int(initial_ok.sum()),
                    resite=int(valid.any(1).sum()),
                    same_site=int(union[idx, initial].sum()),
                    refined=int(union.any(1).sum()),
                    refine_only=int(rr.any(1).sum()),
                    add_after_resite=int((~valid.any(1) & union.any(1)).sum()),
                )
            )
        results[key] = stats
        if top == 0.18:
            # Keep original if it passes, then reselect a direct segment, then try the extra waypoint.
            chosen = np.where(
                initial_ok, initial, np.where(valid.any(1), pick(valid), pick(rr))
            )
            kind = np.select(
                [initial_ok, valid.any(1), rr.any(1)],
                ["keep", "resite", "midpoint"],
                default="defer",
            )
            write(
                "screened.csv",
                [
                    "from",
                    "to",
                    "source_arm",
                    "original",
                    "status",
                    "selected",
                    "old_min_mm",
                    "new_min_mm",
                    "peak_deg",
                ],
                (
                    [
                        s[k],
                        e[k],
                        "LR"[a[k]],
                        h[initial[k]],
                        kind[k],
                        h[chosen[k]] if kind[k] != "defer" else "",
                        round(Z[k, initial[k]] * 1000, 4),
                        round(
                            (lo if kind[k] == "midpoint" else Z)[k, chosen[k]] * 1000, 4
                        )
                        if kind[k] != "defer"
                        else "",
                        round((tilt if kind[k] == "midpoint" else T)[k, chosen[k]], 4)
                        if kind[k] != "defer"
                        else "",
                    ]
                    for k in idx
                ),
            )
            np.savez_compressed(OUT / "midpoint.npz", mid=mid, m_ok=m_ok)
    print(results)
    (OUT / "refine.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
