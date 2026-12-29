"""Aggregate the seed sweep: per-seed overall errors, per-run table, LaTeX rows for the paper."""
import csv
import sys

import numpy as np

KINDS = ["straight", "square", "random"]


def load(path):
    return list(csv.DictReader(open(path)))


def col(rows, method, key, kind=None):
    return np.array([float(r[key]) for r in rows if r["method"] == method and (kind is None or r["run"].endswith(kind))])


configs = {"wheels": [f"runs/wheels_s{s}/metrics.csv" for s in range(3)],
           "rot": [f"runs/rot_s{s}/metrics.csv" for s in range(3)]}
data = {k: [load(p) for p in v] for k, v in configs.items()}

print("== overall mean over 13 runs, per seed (CNN) ==")
for name, seeds in data.items():
    for key in ("ate_m", "rpe_m"):
        per_seed = [col(rows, "cnn", key).mean() for rows in seeds]
        print(f"{name:7s} {key}: seeds {[round(x, 3) for x in per_seed]}  mean {np.mean(per_seed):.3f} +- {np.std(per_seed, ddof=1):.3f}")
base = data["wheels"][0]
print("baselines (deterministic):", {m: round(col(base, m, 'ate_m').mean(), 3) for m in ("dr_wheels", "dr_rotation", "dr_calibrated")})

print("\n== per trajectory type, CNN averaged over seeds (ATE) ==")
for name, seeds in data.items():
    print(name, {k: round(np.mean([col(rows, "cnn", "ate_m", k).mean() for rows in seeds]), 3) for k in KINDS})

runs = sorted({r["run"] for r in base})
print("\n== per-run table (ATE / RPE), CNN = mean over 3 seeds ==")
rows_tex = []
wins = {"wheels_vs_rotbase": 0, "rot_vs_rotbase": 0}
for run in runs:
    def one(rows, m, key):
        return float([r[key] for r in rows if r["run"] == run and r["method"] == m][0])
    def cnn(name, key):
        return np.mean([one(rows, "cnn", key) for rows in data[name]])
    vals = dict(
        dw=(one(base, "dr_wheels", "ate_m"), one(base, "dr_wheels", "rpe_m")),
        dr=(one(base, "dr_rotation", "ate_m"), one(base, "dr_rotation", "rpe_m")),
        cw=(cnn("wheels", "ate_m"), cnn("wheels", "rpe_m")),
        cr=(cnn("rot", "ate_m"), cnn("rot", "rpe_m")))
    wins["wheels_vs_rotbase"] += vals["cw"][0] < vals["dr"][0]
    wins["rot_vs_rotbase"] += vals["cr"][0] < vals["dr"][0]
    name = run.replace("_", r"\_")
    cells = " & ".join(f"{vals[k][0]:.3f}/{vals[k][1]:.3f}" for k in ("dw", "dr", "cw", "cr"))
    rows_tex.append(f"{name} & {cells} \\\\")
    print(run, {k: tuple(round(x, 3) for x in v) for k, v in vals.items()})
print("runs where CNN ATE < DR+rotation ATE:", wins, "of", len(runs))
print("\n== LaTeX rows ==")
print("\n".join(rows_tex))
