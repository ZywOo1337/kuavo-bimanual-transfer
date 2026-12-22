"""Recompute the study in one pass with no network connection or live robot interface."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import run, relay, checks, flight, refine, holdout
import json, csv
import numpy as np
from kinematics import OUT


def run_all():
    run.main()
    f = np.load(OUT / "ik.npz")
    for profile in ["open", "limited", "blocked"]:
        relay.evaluate_relay(f, profile)
    checks.check()
    flight.main()
    refine.main()
    for seed, prefix in [(72496, ""), (168312, "test_")]:
        holdout.experiment(seed, prefix)
        S = json.loads((OUT / (prefix + "holdout.json")).read_text())

        def rows(name):
            with (OUT / (prefix + name + ".csv")).open(encoding="utf-8-sig") as fp:
                return list(csv.DictReader(fp))

        jobs = rows("holdout_jobs")
        test = rows("joint_choice")
        audit = rows("audit401")
        assert len(jobs) == S["cross"]
        assert len(test) == len(audit) == S["refined"]
        assert sum(int(x["passes"]) for x in audit) == S["dense401"]
        assert {(x["source"], x["target"]) for x in jobs if x["method"] != "defer"} == {
            (x["from"], x["to"]) for x in test
        }
        assert all(
            120 <= float(x["min_z_mm"]) and float(x["max_deg"]) <= 15 for x in test
        )
        assert np.isclose(
            np.mean([float(x["joint_rad"]) for x in test]), S["joint_all"]
        )
    print("Verified the trial counts and the saved path metrics.")


if __name__ == "__main__":
    run_all()
    import subprocess, sys

    for file in [
        "advanced.py",
        "reserve.py",
        "audit_extra.py",
        "priority.py",
        "verify.py",
    ]:
        print("Recomputing", file, flush=True)
        subprocess.run([sys.executable, str(OUT.parent / file)], check=True)
