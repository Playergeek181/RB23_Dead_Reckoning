"""Tuned classical baseline: wheel distance scale + blend of rotation and wheel heading rates."""
import numpy as np

from .evaluate import ate
from .odometry import _steps, integrate
from .sync import Run
from .windows import window_size

K_GRID = np.arange(0.8, 1.5001, 0.05)
A_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


def boundary_idx(run: Run, cfg):
    L = window_size(cfg)
    return np.array([0] + [i + L for i in range(0, len(run.t) - L, L)])


def dr_fusion(run: Run, cfg, k_d, a):
    """Distance scaled by k_d; heading rate = a * (-d rotation) + (1 - a) * wheel heading rate."""
    ds, dth_wheel = _steps(run, cfg.wheel_base)
    dth_rot = -np.diff(run.rot, prepend=run.rot[0])
    return integrate(k_d * ds, a * dth_rot + (1 - a) * dth_wheel)


def tune_fusion(train_runs, cfg):
    """Grid-search (k_d, a) minimising the mean boundary ATE over the training runs."""
    best = (np.inf, None)
    gts = {r.name: np.column_stack([r.gt_xy, r.gt_yaw])[boundary_idx(r, cfg)] for r in train_runs}
    for k in K_GRID:
        for a in A_GRID:
            score = np.mean([ate(dr_fusion(r, cfg, k, a)[boundary_idx(r, cfg)], gts[r.name]) for r in train_runs])
            if score < best[0] - 1e-12:
                best = (score, (float(k), float(a)))
    return best[1]
