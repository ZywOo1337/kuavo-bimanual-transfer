"""Matched endpoint intervention. Tighten the numerical IK box before solving."""

import advanced as a
from advanced import *


def run(margin, seed=168312, save=False):
    P, Q, OK = sites(seed)
    il, ir = np.where(
        (OK[0] & ~OK[1])[:, None]
        & (OK[1] & ~OK[0])[None, :]
        & (np.linalg.norm(P[:, None] - P[None, :], axis=2) >= 0.12)
    )

    class Tight(Arm):
        def __init__(self, s):
            super().__init__(s)
            self.lo += np.deg2rad(margin)
            self.hi -= np.deg2rad(margin)

    a.Arm = Tight
    h = []
    o = []
    d = []
    q = []
    pok = []
    for s in "lr":
        arm = Tight(s)
        x, b, *_ = path(arm, H, arm.ready, 65, True)
        h.append(x)
        o.append(b)
        px, pokx, *_ = path(arm, P, arm.ready, 65, True)
        q.append(px)
        pok.append(pokx)
        u = np.r_[np.eye(3), -np.eye(3)] * 0.020
        d.append(
            path(
                arm,
                (H[:, None] + u).reshape(-1, 3),
                np.repeat(x, 6, axis=0).reshape(-1, 7),
                30,
            )[1].reshape(8, -1)
        )
    a.hq = np.stack(h)
    o = np.array(o)
    d = np.array(d)
    q = np.array(q)
    pok = np.stack(pok)
    r = d.all(0).sum(-1)
    M = segments(P, q, pok)
    a.Arm = Arm
    a.hq = hq
    keep = pok[0, il] & pok[1, ir]
    gap = np.minimum(*[np.linalg.norm(P[z, None] - H[None], axis=-1) for z in (il, ir)])
    may = (gap >= 0.08) & keep[:, None] & o.all(0)
    L, R = M[0][:, il], M[1][:, ir]
    A = L[[0, 1, 0, 1]]
    B = R[[0, 1, 1, 0]]
    Z = np.minimum(A[..., 0], B[..., 0])
    T = np.maximum(A[..., 1], B[..., 1])
    C = A[..., 2] + B[..., 2]
    valid = (A[..., 3] * B[..., 3]) > 0
    sel = valid & may & (Z >= 120) & (T <= 15)

    def choice(k):
        mask = sel[:k]
        score = np.where(mask, r, -1).max((0, 2))
        idx = (
            np.where(mask & (r == score[:, None]), C[:k], np.inf)
            .transpose(1, 0, 2)
            .reshape(len(il), -1)
            .argmin(1)
        )
        ind = (idx // 8, np.arange(len(il)), idx % 8)
        return score, C[ind], idx // 8, ids[idx % 8], Z[ind], T[ind]

    sc, cc, mm, si, z, t = choice(2)
    ms, mc, mode, mi, zz, tt = choice(4)
    ok = sc >= 0
    assert (ms[ok] >= sc[ok]).all()
    if margin == 0 and save:
        assert ok.sum() == 16964 and np.isclose(cc[ok].mean(), 33.78143714874669)
    for k, side in enumerate("lr"):
        arm = Arm(side)
        for v in [q[k, pok[k]], np.array(h)[k, o[k]]]:
            if len(v):
                assert (
                    np.degrees(np.minimum(v - arm.lo, arm.hi - v)).min()
                    >= margin - 1e-7
                )
    if save:
        np.savez_compressed(
            OUT / f"reserve_{margin}.npz",
            Q=q,
            pok=pok,
            h=np.array(h),
            o=o,
            r=r,
            d=d,
            il=il,
            ir=ir,
            sc=sc,
            cc=cc,
            mm=mm,
            si=si,
            z=z,
            t=t,
            ms=ms,
            mc=mc,
            mode=mode,
            mi=mi,
            zz=zz,
            tt=tt,
        )
    out = [
        seed,
        margin,
        *(int(v) for v in pok.sum(1)),
        int(o.all(0).sum()),
        " ".join(map(str, ids[o.all(0)])),
        len(keep) * 2,
        keep.sum() * 2,
        may.any(1).sum() * 2,
        ok.sum() * 2,
        (ms >= 0).sum() * 2,
        *(
            [cc[ok].mean(), mc[ok].mean(), sc[ok].mean(), ms[ok].mean()]
            if ok.any()
            else [""] * 4
        ),
    ]
    print(out, flush=True)
    return out


if __name__ == "__main__":
    w = [run(m, save=True) for m in [0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10]]
    w.extend(run(2, seed) for seed in range(38001, 38011))
    write(
        "reserve.csv",
        [
            "seed",
            "margin",
            "L",
            "R",
            "nh",
            "ids",
            "tasks",
            "ends",
            "geometric",
            "common",
            "mix",
            "C",
            "CM",
            "S",
            "SM",
        ],
        w,
    )
