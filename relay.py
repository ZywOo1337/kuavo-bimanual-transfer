"""All ordered tabletop transports. Enumerate one table-supported regrasp if direct selection fails."""

from run import *
from collections import Counter


def evaluate_relay(f, mode="open", quiet=False):
    q, ok, pe, ae, probe, test, dirs = [
        f[k] for k in ["q", "ok", "pe", "ae", "probe", "test", "dirs"]
    ]
    shared = np.flatnonzero(ok.all(0))
    A, B = ok
    direct = ok[:, i] & ok[:, j]
    single = direct.any(0)
    valid = (~single) & ok[:, i].any(0) & ok[:, j].any(0)
    start = i[valid]
    end = j[valid]
    side = ok[:, start].argmax(0)
    other = 1 - side
    assert np.all(ok[other, end])
    n = len(start)
    idx = np.arange(n)
    assert np.all(~ok[other, start]) and np.all(~ok[side, end])
    rng = np.random.default_rng(SEED + 71)
    # Independently sampled re-observation offsets; both arms must pass at the same offset.
    hd = rng.normal(size=(32, 3))
    hd /= np.linalg.norm(hd, axis=1, keepdims=True)
    import hashlib

    key = hashlib.sha256(q.tobytes() + hd.tobytes()).hexdigest()[:12]
    cache = OUT / ("handoff_" + key + ".npz")
    if not cache.exists():
        tests = np.stack(
            [
                [captures(Arm(s), hd * mm / 1000, q[a]) for a, s in enumerate("lr")]
                for mm in (10, 20, 30)
            ]
        )
        np.savez_compressed(cache, tests=tests, hd=hd)
    else:
        tests = np.load(cache)["tests"]
    ready = np.stack([Arm(s).ready for s in "lr"])
    norm = lambda x: np.abs(x).sum(-1)
    aa = q[:, :, 1]
    edge = norm(aa - ready[:, None]) + 2 * norm(aa - q[:, :, 0])

    def length(a, u, v):
        return edge[a, u] + edge[a, v] + norm(aa[a, u] - aa[a, v])

    h = shared[None, :]
    cost = length(side[:, None], start[:, None], h) + length(
        other[:, None], h, end[:, None]
    )

    def d(a, b):
        return np.linalg.norm(GRID[a] - GRID[b], axis=-1)

    eligible = (d(start[:, None], h) >= 0.08 - 1e-8) & (
        d(end[:, None], h) >= 0.08 - 1e-8
    )
    if mode == "blocked":
        # Model unavailability of the nearest-to-centre support station, not an obstacle.
        eligible[:, np.argmin(d(shared, np.array(85)))] = False
    if mode == "limited":
        # Each task has two available supports drawn uniformly without replacement.
        avail = np.argsort(np.random.default_rng(6391).random(eligible.shape), axis=1)[
            :, :2
        ]
        eligible &= np.any(
            np.arange(len(shared))[None, :, None] == avail[:, None, :], axis=2
        )
    both = probe[0, shared] & probe[1, shared]
    plane = both[:, [0, 1, 3, 4]].sum(1)
    spatial = both.sum(1)

    def pick(score, tie):
        S = np.where(eligible, score, -1)
        return np.argmin(np.where(S == S.max(1, keepdims=True), tie, np.inf), axis=1)

    k0 = np.argmin(d(shared, np.array(85)))
    choices = {
        "fixed": np.full(n, k0),
        "nearest": pick(0, d(shared, np.array(85))),
        "shortest": pick(0, cost),
        "planar": pick(plane, cost),
        "robust": pick(spatial, cost),
    }
    result = {}
    records = {}
    counts = {}
    for name, k in choices.items():
        good = eligible[idx, k]
        assignment = shared[k]
        weights = Counter(assignment[good].tolist())
        counts[name] = weights
        result[name] = dict(
            n=int(good.sum()),
            mean=float(cost[idx[good], k[good]].mean()) if good.any() else None,
            common_mean=float(cost[idx[eligible.all(1)], k[eligible.all(1)]].mean())
            if eligible.all(1).any()
            else None,
            uses=weights,
        )
        outcome = []
        for z, mm in enumerate([10, 20, 30]):
            viable = tests[z, :, assignment].all(axis=1) & good[:, None]
            ends = test[side, z, start, 0] & test[other, z, end, 1]
            passed = viable & ends
            outcome.append(passed.sum(1))
            result[name][mm] = dict(
                n=int(passed.sum()),
                rate=float(passed.mean()),
                support=float(viable.mean()),
                ceiling=float(ends.mean()),
            )
        records[name] = [
            np.where(good, assignment, -1),
            np.stack(outcome),
            np.where(good, cost[idx, k], np.nan),
        ]
    summary = {
        "mode": mode,
        "n": n,
        "trials": int(n * 32),
        "direct": int(single.sum()),
        "out_of_grid": int((~valid & ~single).sum()),
        "methods": result,
    }
    summary["sites"] = [
        [
            int(c),
            *np.rint(GRID[c, :2] * 1000).astype(int).tolist(),
            int(plane[t]),
            int(spatial[t]),
            *[int(tests[l, :, c].all(0).sum()) for l in range(3)],
        ]
        for t, c in enumerate(shared)
    ]
    gain = records["robust"][1][1] - records["shortest"][1][1]
    summary["delta"] = {
        "net": int(gain.sum()),
        "positive": int((gain > 0).sum()),
        "negative": int((gain < 0).sum()),
        "neutral": int((gain == 0).sum()),
        "changed": int((records["robust"][0] != records["shortest"][0]).sum()),
    }
    summary["sites_by_method"] = {
        name: dict(Counter(data[0].tolist())) for name, data in records.items()
    }
    # Per-direction paired counts; do not treat shared points as independent observations.
    pairs = []
    for z, mm in enumerate([10, 20, 30]):
        ends = test[side, z, start, 0] & test[other, z, end, 1]
        row = {}
        for name, k in choices.items():
            vals = (
                tests[z, :, shared[k]].all(axis=1) & eligible[idx, k][:, None] & ends
            ).sum(0)
            row[name] = vals
        for g in range(32):
            pairs.append([mm, g, *[v[g] for v in row.values()]])
    write("directions_" + mode + ".csv", ["mm", "index", *choices], pairs)
    write(
        "relay_" + mode + ".csv",
        ["from", "to", "first_arm"]
        + [
            name + "_" + s
            for name in choices
            for s in ["support", "joint_rad", "p10", "p20", "p30"]
        ],
        (
            [
                start[ii],
                end[ii],
                "LR"[side[ii]],
                *[
                    el
                    for h, vec, c in records.values()
                    for el in [
                        h[ii],
                        round(c[ii], 6) if h[ii] >= 0 else "",
                        *vec[:, ii],
                    ]
                ],
            ]
            for ii in range(n)
        ),
    )
    (OUT / ("summary_" + mode + ".json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if not quiet:
        print(mode, n, summary["delta"])
        if mode == "open":
            print(summary["sites"])
        for name, r in result.items():
            print(
                name,
                r["n"],
                round(r["mean"], 3) if r["mean"] is not None else "-",
                [round(100 * r[mm]["rate"], 3) for mm in [10, 20, 30]],
                round(100 * r[20]["support"], 2),
                round(100 * r[20]["ceiling"], 2),
                r["uses"],
            )
    return summary


if __name__ == "__main__":
    f = np.load(OUT / "ik.npz")
    for mode in ["open", "limited", "blocked"]:
        evaluate_relay(f, mode)
