"""Offline bounded arm kinematics. Positions in m, angles in rad. No robot interfaces."""

import numpy as np
from pathlib import Path
from xml.etree import ElementTree as ET
import hashlib, json

ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
OUT = ROOT / "results"
file = D / "biped_v3_arm.urdf"
sha = hashlib.sha256(file.read_bytes()).hexdigest()
assert sha == json.loads((D / "record.json").read_text())["raw_urdf_sha256"]
tree = ET.parse(file)


def col(x):
    return np.fromstring(x, sep=" ")


class Arm:
    def __init__(self, side):
        self.side = side
        self.sign = s = 1 if side == "l" else -1
        joints = [
            tree.find(f'.//joint[@name="zarm_{side}{j}_joint"]')
            for j in [1, 2, 3, 4, 5, 6, 7, "7_end_effector"]
        ]
        for i, j in enumerate(joints):
            assert not np.any(col(j.find("origin").get("rpy")))
            assert j.find("parent").get("link") == (
                "base_link" if i == 0 else joints[i - 1].find("child").get("link")
            )
        self.t = np.array([col(j.find("origin").get("xyz")) for j in joints])
        self.axis = np.array([col(j.find("axis").get("xyz")) for j in joints[:7]])
        self.lo, self.hi = np.array(
            [
                [float(j.find("limit").get(k)) for j in joints[:7]]
                for k in ["lower", "upper"]
            ]
        )
        self.ready = np.deg2rad([0, 35 * s, 0, -90, 0, 0, 0])
        self.alt = np.deg2rad([-35, 12 * s, 35 * s, -70, -25 * s, -15 * s, 15])
        self.rot = np.array(
            [[[0, -z, y], [z, 0, -x], [-y, x, 0]] for x, y, z in self.axis]
        )
        self.sq = self.rot @ self.rot
        a, b = np.deg2rad([45, -s * 20])
        self.goal = np.array([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), -np.cos(a)])

    def fk(self, q, jac=False, links=False):
        q = np.atleast_2d(q)
        R = np.tile(np.eye(3), (len(q), 1, 1))
        p = np.zeros((len(q), 3))
        origin = []
        axis = []
        rr = (
            np.eye(3)
            + np.sin(q)[:, :, None, None] * self.rot
            + (1 - np.cos(q))[:, :, None, None] * self.sq
        )
        for i in range(7):
            p = p + R @ self.t[i]
            origin.append(p)
            if jac:
                axis.append(R @ self.axis[i])
            R = R @ rr[:, i]
        p = p + R @ self.t[7]
        u = -R[:, :, 2]
        if links:
            return np.stack([*origin, p], axis=1)
        if not jac:
            return p, u
        a = np.stack(axis, axis=1)
        jp = np.cross(a, p[:, None, :] - np.stack(origin, axis=1))
        ju = np.cross(a, u[:, None, :])
        return p, u, jp.transpose(0, 2, 1), ju.transpose(0, 2, 1)

    def ik(self, xyz, seed, steps=65):
        q = np.broadcast_to(seed, (len(xyz), 7)).copy()
        w = 0.14
        active = np.arange(len(xyz))
        best = q.copy()
        values = np.full(len(q), np.inf)
        for _ in range(steps):
            if not len(active):
                break
            p, u, jp, ju = self.fk(q[active], jac=True)
            e = xyz[active] - p
            d = self.goal - u
            # Retain the best iterate in normalized tolerance units.
            val = np.maximum(
                np.linalg.norm(e, axis=1) / 0.005,
                np.linalg.norm(d, axis=1) / (2 * np.sin(np.deg2rad(2.5))),
            )
            mask = val < values[active]
            index = active[mask]
            best[index] = q[index]
            values[index] = val[mask]
            work = val > 0.08
            active = active[work]
            if not len(active):
                break
            J = np.concatenate([jp[work], w * ju[work]], axis=1)
            r = np.c_[e[work], w * d[work]]
            jt = J.transpose(0, 2, 1)
            v = np.linalg.solve(J @ jt + 0.025**2 * np.eye(6), r[:, :, None])
            dq = (jt @ v)[:, :, 0]
            q[active] = np.clip(
                q[active] + dq / np.maximum(1, np.abs(dq).max(1)[:, None] / 0.22),
                self.lo,
                self.hi,
            )
        return best, values


def inspect():
    hist = json.loads((D / "standing.json").read_text())
    sen = hist["topics"]["/sensors_data_raw"]
    out = {
        "sha": sha,
        "n": sen["received_count"],
        "duration": hist["measurement_seconds"],
        "vmax": sen["max_abs_arm_velocity"],
        "ready": hist["hardware_ready_after"],
        "version": hist["robot_version"],
    }
    for i, side in enumerate("lr"):
        a = Arm(side)
        q = np.array(sen["first"]["q_arms"][i * 7 : (i + 1) * 7])
        assert np.all((q >= a.lo) & (q <= a.hi))
        p0 = a.fk(q)[0][0]
        p1 = a.fk(sen["last"]["q_arms"][i * 7 : (i + 1) * 7])[0][0]
        J = a.fk(q, jac=True)
        ps, us = a.fk(q + 1e-6 * np.eye(7))
        err = np.abs(
            (np.c_[ps, us] - np.c_[J[0], J[1]]) / 1e-6 - np.vstack((J[2][0], J[3][0])).T
        ).max()
        assert err < 2e-6
        out[side] = dict(
            first_mm=(p0 * 1000).tolist(),
            last_mm=(p1 * 1000).tolist(),
            zero_mm=(a.fk(np.zeros(7))[0][0] * 1000).tolist(),
            ready_mm=(a.fk(a.ready)[0][0] * 1000).tolist(),
            jac_check=float(err),
            delta_mm=float(1000 * np.linalg.norm(p1 - p0)),
            span_deg=np.rad2deg(
                np.array(sen["arm_max"])[7 * i : 7 * i + 7]
                - np.array(sen["arm_min"])[7 * i : 7 * i + 7]
            ).tolist(),
        )
    return out


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
