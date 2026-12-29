"""Analyses requested by the simulated review (see paper/review/review_report.md).

  python scripts/review_analysis.py trial   # baselines, extra metrics, clustered bootstrap, uncertainty, drift, nested selection
  python scripts/review_analysis.py type    # leave-one-trajectory-type-out
  python scripts/review_analysis.py abl     # channel ablations
Writes runs/review_<part>.json and prints tables.
"""
import csv
import json
import sys

import numpy as np
import torch

from deadreckon.baselines import boundary_idx, dr_fusion, tune_fusion
from deadreckon.config import load_config
from deadreckon.evaluate import ate, correct_trajectory, extra_metrics, rpe
from deadreckon.model import ResidualCNN
from deadreckon.odometry import dr_calibrated, dr_rotation_heading, dr_wheels, fit_calibration
from deadreckon.stats import cluster_bootstrap, uncertainty_stats
from deadreckon.train import fold_key, make_folds, trial_of
from deadreckon.windows import make_windows
from deadreckon.train import load_runs

torch.set_num_threads(2)
CFG = {"wheels": load_config("config.yaml"), "rot": load_config("config_rot.yaml")}
RUNS = {r.name: r for r in load_runs(CFG["wheels"])}
SEEDS = (0, 1, 2)


def gt_at(run, idx):
    return np.column_stack([run.gt_xy, run.gt_yaw])[idx]


def metrics(est, run, idx, cfg):
    gt = gt_at(run, idx)
    rate = cfg.rate_hz / (idx[1] - idx[0])
    m = {"ate": ate(est, gt), **extra_metrics(est, gt, rate)}
    m["final_pct"] = 100 * m["final_err"] / m["path_len"]
    m["ate_pct"] = 100 * m["ate"] / m["path_len"]
    return m


def load_model(path):
    m = ResidualCNN()
    m.load_state_dict(torch.load(path))
    m.eval()
    return m


def traj_ate(model, run, cfg):
    est, idx = correct_trajectory(model, run, cfg)
    return ate(est, gt_at(run, idx))


def classical(run, train_runs, cfg):
    """Deterministic baselines for one test run (calibration / fusion tuned on train_runs only)."""
    idx = boundary_idx(run, cfg)
    k = fit_calibration(train_runs, cfg.wheel_base)
    k_d, a = tune_fusion(train_runs, cfg)
    out = {"dr_wheels": dr_wheels(run, cfg.wheel_base), "dr_rotation": dr_rotation_heading(run),
           "dr_calibrated": dr_calibrated(run, k, cfg.wheel_base), "tuned_fusion": dr_fusion(run, cfg, k_d, a)}
    return idx, {m: metrics(p[idx], run, idx, cfg) for m, p in out.items()}, (k_d, a)


def mean_over(ms, key):
    return float(np.mean([m[key] for m in ms]))


def part_trial():
    per_run = {}            # method -> run -> metrics (CNN: seed mean)
    fusion_params = []
    unc = {"wheels": [[], [], []], "rot": [[], [], []]}
    nested = {s: [] for s in SEEDS}
    cnn_runs = {b: {s: {} for s in SEEDS} for b in CFG}
    for train_names, test_names in make_folds(list(RUNS), "trial"):
        trial = fold_key(test_names)
        train_runs = [RUNS[n] for n in train_names]
        for n in test_names:
            idx, cl, params = classical(RUNS[n], train_runs, CFG["rot"])
            fusion_params.append(params)
            for m, v in cl.items():
                per_run.setdefault(m, {})[n] = v
        for b, cfg in CFG.items():
            for s in SEEDS:
                model = load_model(f"runs/{'wheels' if b == 'wheels' else 'rot'}_s{s}/fold_{trial}.pt")
                for n in test_names:
                    est, idx = correct_trajectory(model, RUNS[n], cfg)
                    cnn_runs[b][s][n] = metrics(est, RUNS[n], idx, cfg)
                    X, y, _ = make_windows(RUNS[n], cfg)
                    mu, lv = model.predict(torch.tensor(X, dtype=torch.float32))
                    unc[b][0].append(mu.numpy()); unc[b][1].append(lv.numpy()); unc[b][2].append(y)
    for b in CFG:
        name = "cnn_wheel" if b == "wheels" else "cnn_rot"
        for n in RUNS:
            runs_s = [cnn_runs[b][s][n] for s in SEEDS]
            per_run.setdefault(name, {})[n] = {k: float(np.mean([r[k] for r in runs_s])) for k in runs_s[0]}
    names = sorted(RUNS)
    trials = [trial_of(n) for n in names]
    keys = ["ate", "ate_start", "final_pct", "ate_pct", "rpe2", "rpe4", "rpe8"]
    print("\n== 13-run means (CNN = mean over 3 seeds) ==")
    print(f"{'method':14s} " + " ".join(f"{k:>10s}" for k in keys))
    summary = {}
    for m in ["dr_wheels", "dr_calibrated", "dr_rotation", "tuned_fusion", "cnn_wheel", "cnn_rot"]:
        summary[m] = {k: mean_over([per_run[m][n] for n in names], k) for k in keys}
        print(f"{m:14s} " + " ".join(f"{summary[m][k]:10.3f}" for k in keys))
    print("tuned fusion params (k_d, a) per fold-run:", sorted(set(fusion_params)))

    print("\n== paired differences, trial-clustered bootstrap 95% CI (negative = first better) ==")
    pairs = [("cnn_rot", "dr_rotation"), ("cnn_rot", "tuned_fusion"), ("cnn_wheel", "dr_wheels"), ("cnn_rot", "cnn_wheel")]
    boot = {}
    for a_, b_ in pairs:
        for k in ("ate", "rpe4"):
            d = np.array([per_run[a_][n][k] - per_run[b_][n][k] for n in names])
            lo, hi = cluster_bootstrap(d, trials)
            wins = int((d < 0).sum())
            boot[f"{a_}-{b_}:{k}"] = {"mean": float(d.mean()), "lo": lo, "hi": hi, "wins": wins}
            print(f"{a_:9s} - {b_:12s} {k:5s} mean {d.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  wins {wins}/13")

    print("\n== uncertainty calibration (held-out windows, pooled folds and seeds) ==")
    unc_res = {}
    for b in CFG:
        mu, lv, y = (np.concatenate(unc[b][i]) for i in range(3))
        st = uncertainty_stats(mu, lv, y)
        per_comp = [uncertainty_stats(mu[:, c:c + 1], lv[:, c:c + 1], y[:, c:c + 1]) for c in range(3)]
        unc_res[b] = {"all": st, "components(dx,dy,dtheta)": per_comp}
        print(b, {k: round(v, 3) for k, v in st.items()}, "| per component cov1:", [round(c["cov1"], 2) for c in per_comp],
              "cov2:", [round(c["cov2"], 2) for c in per_comp], "| n windows", len(mu))

    print("\n== rotation signal vs OptiTrack yaw (heading error drift) ==")
    drift = []
    for n in names:
        r = RUNS[n]
        err = -(r.rot - r.rot[0]) - (r.yaw_opti - r.yaw_opti[0])
        slope = np.polyfit(r.t, err, 1)[0] * 60 * 180 / np.pi
        drift.append((n, float(slope), float(np.degrees(np.abs(err).max())), float(r.t[-1])))
    sl = np.array([d[1] for d in drift])
    print(f"drift slope [deg/min]: median {np.median(np.abs(sl)):.2f}, max {np.abs(sl).max():.2f}; "
          f"max |heading error| {max(d[2] for d in drift):.1f} deg; run durations {min(d[3] for d in drift):.0f}-{max(d[3] for d in drift):.0f} s")
    for d in drift:
        print(f"   {d[0]:17s} slope {d[1]:+6.2f} deg/min  max|err| {d[2]:5.1f} deg  ({d[3]:.0f} s)")

    print("\n== nested backbone selection (choose backbone by validation-trial ATE inside the training set) ==")
    chosen_ate = {n: [] for n in names}
    n_rot = 0
    n_sel = 0
    for train_names, test_names in make_folds(list(RUNS), "trial"):
        trial = fold_key(test_names)
        val_trial = max(trial_of(n) for n in train_names)
        val_runs = [RUNS[n] for n in train_names if trial_of(n) == val_trial]
        for s in SEEDS:
            val_ate = {}
            for b, cfg in CFG.items():
                model = load_model(f"runs/{'wheels' if b == 'wheels' else 'rot'}_s{s}/fold_{trial}.pt")
                val_ate[b] = np.mean([traj_ate(model, r, cfg) for r in val_runs])
            pick = min(val_ate, key=val_ate.get)
            n_sel += 1
            n_rot += pick == "rot"
            for n in test_names:
                chosen_ate[n].append(cnn_runs[pick][s][n]["ate"])
    sel = float(np.mean([np.mean(v) for v in chosen_ate.values()]))
    print(f"backbone chosen = rotation in {n_rot}/{n_sel} (fold, seed) pairs; nested-selected CNN mean ATE {sel:.3f} m "
          f"(rotation-only {summary['cnn_rot']['ate']:.3f}, wheel-only {summary['cnn_wheel']['ate']:.3f})")
    json.dump({"summary": summary, "bootstrap": boot, "uncertainty": unc_res, "drift": drift,
               "nested": {"rot_chosen": int(n_rot), "pairs": n_sel, "ate": sel},
               "per_run": per_run}, open("runs/review_trial.json", "w"), indent=1)


def read_metrics(path):
    return list(csv.DictReader(open(path)))


def part_type():
    kinds = ["random", "square", "straight"]
    print("\n== leave-one-trajectory-type-out (mean ATE / RPE4 over held-out runs; CNN = 3-seed mean) ==")
    res = {}
    for k in kinds:
        base = None
        row = {}
        for b in ("wheels", "rot"):
            rows = [read_metrics(f"runs/type_{b}_s{s}/metrics.csv") for s in SEEDS]
            sel = lambda rr, m, key: [float(r[key]) for r in rr if r["method"] == m and r["run"].endswith(k)]
            row[f"cnn_{b}"] = (float(np.mean([np.mean(sel(rr, "cnn", "ate_m")) for rr in rows])),
                              float(np.mean([np.mean(sel(rr, "cnn", "rpe_m")) for rr in rows])),
                              float(np.std([np.mean(sel(rr, "cnn", "ate_m")) for rr in rows], ddof=1)))
            base = rows[0]
        for m in ("dr_wheels", "dr_calibrated", "dr_rotation"):
            row[m] = (float(np.mean([float(r["ate_m"]) for r in base if r["method"] == m and r["run"].endswith(k)])),
                      float(np.mean([float(r["rpe_m"]) for r in base if r["method"] == m and r["run"].endswith(k)])), 0.0)
        # tuned fusion: tune on the training types, test on the held-out type
        train_runs = [r for n, r in RUNS.items() if not n.endswith(k)]
        k_d, a = tune_fusion(train_runs, CFG["rot"])
        fm = [metrics(dr_fusion(RUNS[n], CFG["rot"], k_d, a)[boundary_idx(RUNS[n], CFG["rot"])], RUNS[n], boundary_idx(RUNS[n], CFG["rot"]), CFG["rot"])
              for n in RUNS if n.endswith(k)]
        row["tuned_fusion"] = (mean_over(fm, "ate"), mean_over(fm, "rpe4"), 0.0)
        res[k] = row
        print(f"held-out {k}:")
        for m, v in row.items():
            print(f"   {m:14s} ATE {v[0]:.3f}  RPE4 {v[1]:.3f}" + (f"  (seed std ATE {v[2]:.3f})" if v[2] else ""))
    allr = {m: {"ate": float(np.mean([res[k][m][0] for k in kinds])), "rpe4": float(np.mean([res[k][m][1] for k in kinds]))} for m in res["square"]}
    json.dump({"per_type": res, "mean_over_types": allr}, open("runs/review_type.json", "w"), indent=1)


def part_abl():
    print("\n== channel ablations, rotation backbone, trial folds (13-run mean over runs; mean and std over 3 seeds) ==")
    out = {}
    entries = [("full (reference)", [f"runs/rot_s{s}/metrics.csv" for s in SEEDS])] + \
              [(lab, [f"runs/abl_{k}_s{s}/metrics.csv" for s in SEEDS]) for k, lab in
               (("nocmd", "no cmd_vel"), ("nopitch", "no pitch"), ("norot", "no d_rotation"), ("nowheels", "no wheel increments"))]
    for lab, paths in entries:
        ates = [np.mean([float(r["ate_m"]) for r in read_metrics(p) if r["method"] == "cnn"]) for p in paths]
        rpes = [np.mean([float(r["rpe_m"]) for r in read_metrics(p) if r["method"] == "cnn"]) for p in paths]
        out[lab] = {"ate": float(np.mean(ates)), "ate_sd": float(np.std(ates, ddof=1)), "rpe": float(np.mean(rpes)), "rpe_sd": float(np.std(rpes, ddof=1))}
        print(f"{lab:22s} ATE {np.mean(ates):.3f} +- {np.std(ates, ddof=1):.3f}   RPE4 {np.mean(rpes):.3f} +- {np.std(rpes, ddof=1):.3f}")
    json.dump(out, open("runs/review_abl.json", "w"), indent=1)


if __name__ == "__main__":
    {"trial": part_trial, "type": part_type, "abl": part_abl}[sys.argv[1]]()
