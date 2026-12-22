"""Extra screen of the nominal elevated transfer, independent of disturbance sweep."""

from run import *


def main():
    f = np.load(OUT / "ik.npz")
    ok = f["ok"]
    q = f["q"]
    shared = np.flatnonzero(ok.all(0))
    pick = (ok[:, i] & ok[:, j]).any(0)
    cross = ~pick & ok[:, i].any(0) & ok[:, j].any(0)
    s = i[cross]
    e = j[cross]
    a = ok[:, s].argmax(0)
    b = 1 - a
    pairs = list(product(range(N), shared))

    def sample(n):
        alpha = np.linspace(0, 1, n)[None, :, None]
        z = np.full((2, N, N), np.nan)
        angle = z.copy()
        for arm, side in enumerate("lr"):
            model = Arm(side)
            p, r = np.array([(u, v) for u, v in pairs if ok[arm, u]]).T
            qt = (1 - alpha) * q[arm, p, None, 1, :] + alpha * q[arm, r, None, 1, :]
            xyz, d = model.fk(qt.reshape(-1, 7))
            z[arm, p, r] = xyz[:, 2].reshape(-1, n).min(1)
            angle[arm, p, r] = (
                np.rad2deg(np.arccos(np.clip(d @ model.goal, -1, 1)))
                .reshape(-1, n)
                .max(1)
            )
        return z, angle

    reports = {}
    for n in [21, 81]:
        z, ang = sample(n)
        h = shared[None, :]
        hmin = np.minimum(z[a[:, None], s[:, None], h], z[b[:, None], e[:, None], h])
        tilt = np.maximum(
            ang[a[:, None], s[:, None], h], ang[b[:, None], e[:, None], h]
        )
        eligible = np.all(
            [
                np.linalg.norm(GRID[k, None] - GRID[h], axis=2) >= 0.08 - 1e-8
                for k in [s, e]
            ],
            axis=0,
        )
        assert np.isfinite(hmin).all() and np.isfinite(tilt).all()

        def screen(name):
            lookup = {int(v): k for k, v in enumerate(shared)}
            with (OUT / "relay_open.csv").open(encoding="utf-8-sig") as src:
                plan = np.array(
                    [lookup[int(r[name + "_support"])] for r in csv.DictReader(src)]
                )
            idx = np.arange(len(s))
            lo = hmin[idx, plan]
            peak = tilt[idx, plan]
            passed = (hmin >= 0.12) & (tilt <= 15) & eligible
            return dict(
                over=int((lo >= 0.12).sum()),
                tilt=int((peak <= 15).sum()),
                both=int(passed[idx, plan].sum()),
                any_site=int(passed.any(1).sum()),
                min_z_mm=float(lo.min() * 1e3),
                worst_deg=float(peak.max()),
                median_z_mm=float(np.median(lo) * 1e3),
                median_dev=float(np.median(peak)),
            )

        reports[n] = {name: screen(name) for name in ("shortest", "robust")}
        if n == 81:
            write(
                "segment.csv",
                ["from", "to", "via", "min_z_mm", "max_axis_deg"],
                (
                    [
                        s[k],
                        e[k],
                        shared[m],
                        round(hmin[k, m] * 1e3, 6),
                        round(tilt[k, m], 5),
                    ]
                    for k, m in zip(*np.where(eligible))
                ),
            )
            np.savez_compressed(
                OUT / "flight.npz",
                s=s,
                e=e,
                side=a,
                shared=shared,
                z=hmin,
                tilt=tilt,
                eligible=eligible,
            )
    print(reports)
    (OUT / "segments.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
