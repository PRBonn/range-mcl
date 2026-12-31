#!/usr/bin/env python3
"""Demo: localise the KITTI 07 drive in the authors' mesh map, then check the trajectory against the ground truth.

Environment: DATA_DIR (demo data, fetched when missing), OUTPUT_DIR (default: a temporary folder), SEEDS (default "0").
RESULT is PASS when all three criteria hold for every seed. The speed is printed, but it is not a criterion.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LOCATION_LIMIT = 0.83  # m, worst row of Table III of the paper (other datasets)
YAW_LIMIT = 3.87  # deg, same table


def frame_times(log_file):
    """Seconds per frame before and after convergence, and the frame of convergence, from the authors' output."""
    before, after, converged = [], [], None
    with open(log_file) as stream:
        for line in stream:
            if line.startswith("Converged!"):
                converged = len(before)
            match = re.match(r"finished frame \d+ with time of: +(\S+) s", line)
            if match:
                (before if converged is None else after).append(float(match.group(1)))
    return before, after, converged


def localise(data, mesh, out, extra=()):
    """One run in its own process. Returns the independent evaluation with the timing added."""
    log_file = out.replace(".npz", ".log")
    command = [sys.executable, os.path.join(HERE, "run_mcl.py"), "--data", data, "--mesh", mesh, "--out", out]
    with open(log_file, "w") as log:
        code = subprocess.run(command + list(extra), stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    if not os.path.exists(out):
        with open(log_file) as log:
            print(log.read()[-3000:])
        raise SystemExit("[demo] RESULT: FAIL (the localisation stopped with code %d)" % code)
    text = subprocess.run([sys.executable, os.path.join(HERE, "evaluate_independent.py"), out, data],
                          stdout=subprocess.PIPE, check=True).stdout
    report = json.loads(text)
    before, after, converged = frame_times(log_file)
    report["exit_code"] = code
    report["converged_after_frames"] = converged
    report["max_frame_s"] = max(before + after)
    report["frame_s_after_convergence"] = sum(after) / len(after) if after else None
    return report


def main():
    data_dir = os.environ.get("DATA_DIR", "/data")
    subprocess.run(["bash", os.path.join(HERE, "fetch_data.sh"), data_dir], check=True)
    out_dir = os.environ.get("OUTPUT_DIR") or tempfile.mkdtemp(prefix="range_mcl_")
    os.makedirs(out_dir, exist_ok=True)
    data, mesh = os.path.join(data_dir, "07"), os.path.join(data_dir, "mesh_kitti_07.ply")

    passed = True
    for seed in os.environ.get("SEEDS", "0").split():
        report = localise(data, mesh, os.path.join(out_dir, "tracking_seed%s.npz" % seed), ["--seed", seed])
        print("[demo] seed", seed, json.dumps(report))
        criteria = [
            ("location error below 5 m at every 100th frame", "%s" % report["success"], report["success"]),
            ("location RMSE <= %.2f m" % LOCATION_LIMIT, "%.3f m" % report["location_rmse_m"],
             report["location_rmse_m"] <= LOCATION_LIMIT),
            ("yaw RMSE <= %.2f deg" % YAW_LIMIT, "%.2f deg" % report["yaw_rmse_deg"],
             report["yaw_rmse_deg"] <= YAW_LIMIT)]
        for name, value, good in criteria:
            print("[demo] seed %s: %-46s %-9s %s" % (seed, name, value, "PASS" if good else "FAIL"))
            passed &= bool(good)
        print("[demo] seed %s: for information: odometry alone %.1f m" % (seed, report["dead_reckoning_rmse_m"]))
        if report["frame_s_after_convergence"]:
            print("[demo] seed %s: for information: %.1f Hz after convergence (paper: 21.8 Hz on a GTX 1080 Ti, other "
                  "map)" % (seed, 1 / report["frame_s_after_convergence"]))
    print("[demo] RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
