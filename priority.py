"""A posteriori height preference, paired to the old hard feasibility rule."""

from advanced import *

e = np.load(OUT / "extra.npz")
A, B, Y = e["base"], e["primary"], e["mix"]
Z, T, C, G, V = (e[k] for k in ("Z", "T", "C", "eligible", "valid"))
F = (Z >= 120) & (T <= 15) & (G >= 80) & V
keep = F.any((0, 2))
ik = np.flatnonzero(keep)


def solve(h, preserve):
    preferred = F & (Z >= h)
    if preserve:
        preferred &= r == Y[:, 3, None]
    use = preferred.any((0, 2))
    allow = np.where(use[None, :, None], preferred, F)
    q = np.where(allow, r, -1).max((0, 2))
    sel = (
        np.where(allow & (r == q[:, None]), C, np.inf)
        .transpose(1, 0, 2)
        .reshape(len(keep), -1)
        .argmin(1)
    )
    idx = sel[keep] // 8, ik, sel[keep] % 8
    assert np.array_equal(q >= 0, keep)
    if preserve:
        assert np.array_equal(q[keep], Y[keep, 3])
    if h == 120:
        assert np.allclose(Y[keep, 4], C[idx])
    if h == 125:
        write(
            f"preferred_{int(preserve)}.csv",
            [
                "left",
                "right",
                "site",
                "mode",
                "score",
                "z",
                "angle",
                "cost",
                "preferred",
            ],
            zip(
                e["il"][ik],
                e["ir"][ik],
                ids[idx[2]],
                idx[0],
                q[ik],
                Z[idx],
                T[idx],
                C[idx],
                use[ik].astype(int),
            ),
        )
    return [
        int(preserve),
        h,
        len(ik) * 2,
        int(2 * use.sum()),
        int(2 * (~use[ik]).sum()),
        int(2 * (Z[idx] < 125).sum()),
        float(q[ik].mean()),
        int(2 * (q[ik] < Y[keep, 3]).sum()),
        C[idx].mean(),
        100 * (1 - C[idx].mean() / A[keep, 4].mean()),
        np.min(Z[idx]),
        np.quantile(Z[idx], 0.05),
    ]


def main():
    s = [solve(z, mode) for mode in [True, False] for z in range(120, 151)]
    write(
        "preferred.csv",
        [
            "preserve",
            "height",
            "n",
            "meet",
            "fallback",
            "below125",
            "score",
            "lower_score",
            "cost",
            "gain",
            "minz",
            "z05",
        ],
        s,
    )
    for row in s:
        if row[1] in (120, 125, 130, 140):
            print(row)
    from audit_extra import audit

    for mode in [1, 0]:
        print("Dense", mode, audit(0, mode))


if __name__ == "__main__":
    main()
