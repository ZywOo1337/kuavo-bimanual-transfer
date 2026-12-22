"""Reconcile aggregate results from individual cases. No motion or network interfaces."""

import csv, json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent / "results"


def rows(key):
    with (R / (key + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def verify():
    t = rows("test_joint_choice")
    f = np.load(R / "extra.npz")
    x = f["primary"]
    y = f["mix"]
    b = f["base"]
    k = x[:, 0] == 1
    assert np.array_equal(k, y[:, 0] == 1)
    records = {(int(d["from"]), int(d["to"])): d for d in t}
    assert len(t) == len(records) == int(2 * k.sum()) == 33928
    idxL = f["il"]
    idxR = f["ir"]
    for i in np.flatnonzero(k):
        l, r = int(idxL[i]), int(idxR[i])
        for key in ((l, r), (r, l)):
            old = records[key]
            assert int(old["mode"]) == x[i, 1] and int(old["site"]) == x[i, 2]
            assert abs(float(old["joint_rad"]) - x[i, 4]) < 1.0e-7
    assert np.all(y[k, 3] >= x[k, 3])
    assert np.all(y[k, 4] <= x[k, 4] + 1e-7 + 1000 * (y[k, 3] > x[k, 3]))
    reports = [s[k, 4].mean() for s in (b, x, y)]
    assert np.allclose(
        reports, [35.83470334177728, 33.78143714874669, 33.188090732563886]
    )
    counts = np.bincount(y[k, 1].astype(int)) * 2
    assert counts.sum() == 33928
    assert len(rows("subsets")) == 255 and len(rows("seeds")) == 12
    sums = {s["policy"]: int(s["passed"]) for s in rows("overall")}
    assert all(sum(int(v[key]) for v in rows("pairs")) == n for key, n in sums.items())
    assert sums["robust"] == 16531822
    dense = []
    for name in ["dense_0", "preferred_dense_1", "preferred_dense_0", "dense_2"]:
        a = np.loadtxt(R / (name + ".csv"), delimiter=",", skiprows=1)
        assert (a[:, -1] == 1).all()
        if name == "dense_2":
            assert a[:, 6].min() >= 2 - 1e-7
        dense.append([name, 2 * len(a), int(2 * (a[:, 4] < 125).sum()), a[:, 7].mean()])
    assert [v[2] for v in dense] == [4186, 246, 0, 3840] and dense[3][1] == 30454
    out = dict(
        paired_means=reports,
        modes=counts.tolist(),
        dense=dense,
        drop_pct=(1 - reports[2] / reports[0]) * 100,
    )
    (R / "verified.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    verify()
