"""Corrected-trajectory construction, ATE/RPE metrics and leave-one-trial-out evaluation."""
import argparse
import csv
import json
import os

import numpy as np
import torch

from .config import load_config
from .model import ResidualCNN
from .odometry import baseline_poses, dr_calibrated, dr_rotation_heading, dr_wheels, fit_calibration, wrap
from .sync import Run
from .train import fold_key, load_runs, make_folds
from .windows import apply_drop, channels, relative_motion, window_size

METHODS = ["dr_wheels", "dr_rotation", "dr_calibrated", "cnn"]


def compose(pose, inc):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.array([pose[0] + c * inc[0] - s * inc[1], pose[1] + s * inc[0] + c * inc[1], wrap(pose[2] + inc[2])])


def correct_trajectory(model, run: Run, cfg):
    """Chain non-overlapping windows: pose <- pose (+) (dead-reckoned motion + predicted residual).
    Returns (poses (K+1,3), sample indices (K+1,)). Windows with invalid samples get zero residual."""
    L = window_size(cfg)
    dr = baseline_poses(run, cfg)
    ch = apply_drop(channels(run), cfg)
    pose, poses, idx = np.zeros(3), [np.zeros(3)], [0]
    for i in range(0, len(run.t) - L, L):
        inc = relative_motion(dr, i, i + L)
        if run.valid[i:i + L + 1].all():
            x = torch.tensor(ch[:, i + 1:i + L + 1][None], dtype=torch.float32)
            inc = inc + model.predict(x)[0][0].numpy()
        pose = compose(pose, inc)
        poses.append(pose)
        idx.append(i + L)
    return np.array(poses), np.array(idx)


def _align(est, gt):
    """Rigid (rotation + translation) alignment of est onto gt (Umeyama, no scale)."""
    me, mg = est.mean(0), gt.mean(0)
    U, _, Vt = np.linalg.svd((gt - mg).T @ (est - me))
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return (est - me) @ R.T + mg


def ate(est, gt):
    e, g = est[:, :2], gt[:, :2]
    return float(np.sqrt(np.mean(np.sum((_align(e, g) - g) ** 2, axis=1))))


def rpe(est, gt, delta_s, rate_hz):
    k = int(round(delta_s * rate_hz))
    errs = [np.linalg.norm(relative_motion(est, i, i + k)[:2] - relative_motion(gt, i, i + k)[:2])
            for i in range(0, len(est) - k)]
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")


def extra_metrics(est, gt, rate_hz):
    """Start-aligned error, final error, GT path length and RPE at 2/4/8 s horizons (est/gt: (N,3) poses)."""
    c, s_ = np.cos(gt[0, 2]), np.sin(gt[0, 2])
    R = np.array([[c, -s_], [s_, c]])
    aligned = est[:, :2] @ R.T + gt[0, :2]                     # est starts at the origin with heading 0
    err = np.linalg.norm(aligned - gt[:, :2], axis=1)
    return {"ate_start": float(np.sqrt(np.mean(err ** 2))), "final_err": float(err[-1]),
            "path_len": float(np.sum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))),
            **{f"rpe{h}": rpe(est, gt, float(h), rate_hz) for h in (2, 4, 8)}}


def evaluate_fold(model, test_runs, train_runs, cfg, rpe_s=4.0):
    k = fit_calibration(train_runs, cfg.wheel_base)
    rows = []
    for run in test_runs:
        cnn, idx = correct_trajectory(model, run, cfg)
        gt = np.column_stack([run.gt_xy, run.gt_yaw])[idx]
        traj = {"dr_wheels": dr_wheels(run, cfg.wheel_base)[idx], "dr_rotation": dr_rotation_heading(run)[idx],
                "dr_calibrated": dr_calibrated(run, k, cfg.wheel_base)[idx], "cnn": cnn}
        rate = cfg.rate_hz / (idx[1] - idx[0])
        for m, est in traj.items():
            rows.append({"run": run.name, "method": m, "ate_m": ate(est, gt),
                         "rpe_m": rpe(est, gt, rpe_s, rate), "qc_yaw_ok": run.qc_yaw_ok})
        yield rows[-4:], run, idx, traj, gt


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", required=True, help="directory written by deadreckon.train")
    ap.add_argument("--folds", choices=["trial", "type"], default="trial")
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = load_config(a.config)
    runs = {r.name: r for r in load_runs(cfg)}
    rows = []
    os.makedirs(os.path.join(a.model, "plots"), exist_ok=True)
    for train_names, test_names in make_folds(list(runs), a.folds):
        trial = fold_key(test_names, a.folds)
        model = ResidualCNN()
        model.load_state_dict(torch.load(os.path.join(a.model, f"fold_{trial}.pt")))
        model.eval()
        for r, run, idx, traj, gt in evaluate_fold(model, [runs[n] for n in test_names],
                                                   [runs[n] for n in train_names], cfg):
            rows += r
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(*gt[:, :2].T, "k", lw=2, label="OptiTrack")
            for m, est in traj.items():
                ax.plot(*_align(est[:, :2], gt[:, :2]).T, lw=1, label=m)
            ax.set_aspect("equal"); ax.legend(fontsize=7); ax.set_title(run.name)
            fig.savefig(os.path.join(a.model, "plots", f"{run.name}.png"), dpi=110); plt.close(fig)
    with open(os.path.join(a.model, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{'trajectory':10s} " + " ".join(f"{m:>14s}" for m in METHODS) + "   (mean ATE [m], lower is better)")
    for kind in ("straight", "square", "random", "ALL"):
        sel = [r for r in rows if kind == "ALL" or r["run"].endswith(kind)]
        print(f"{kind:10s} " + " ".join(f"{np.mean([r['ate_m'] for r in sel if r['method'] == m]):14.3f}" for m in METHODS))


if __name__ == "__main__":
    main()
