"""Dead-reckoning baselines (same kinematics as scripts/reconstruct_dead_reckoning.py)."""
import numpy as np

from .sync import Run


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _steps(run: Run, wheel_base, angular_sign=1.0):
    dl = np.diff(run.left, prepend=run.left[0])
    dr = np.diff(run.right, prepend=run.right[0])
    return (dl + dr) / 2, angular_sign * (dr - dl) / wheel_base


def integrate(ds, dth):
    """Midpoint-heading integration. Returns poses (N,3) starting at the origin."""
    theta = np.cumsum(dth)
    mid = theta - dth / 2
    x = np.cumsum(ds * np.cos(mid))
    y = np.cumsum(ds * np.sin(mid))
    return np.stack([x, y, wrap(theta)], 1)


def dr_wheels(run: Run, wheel_base, angular_sign=1.0):
    ds, dth = _steps(run, wheel_base, angular_sign)
    return integrate(ds, dth)


def dr_rotation_heading(run: Run):
    """Wheel distance with heading taken from the onboard `rotation` (sign opposite to yaw)."""
    ds, _ = _steps(run, 1.0)
    dth = -np.diff(run.rot, prepend=run.rot[0])
    return integrate(ds, dth)


def fit_calibration(runs, wheel_base, angular_sign=1.0, win=20, stride=5):
    """Least-squares scale factors (k_dist, k_heading), fit on `win`-step windows.

    Per-step increments are too noisy at 10 Hz (regression dilution), so both factors are fit
    on window sums, the same scale the CNN labels use.
    """
    num_d = den_d = num_h = den_h = 0.0
    for run in runs:
        ds, dth = _steps(run, wheel_base, angular_sign)
        gt_step = np.hypot(*np.diff(run.gt_xy, axis=0, prepend=run.gt_xy[:1]).T)
        gt_dth = wrap(np.diff(run.gt_yaw, prepend=run.gt_yaw[0]))
        bad = np.concatenate([[0], np.cumsum(~run.valid)])
        csum = lambda v: np.concatenate([[0.0], np.cumsum(v)])
        c_ds, c_gs, c_dth, c_gth = csum(np.abs(ds)), csum(gt_step), csum(dth), csum(gt_dth)
        for i in range(0, len(ds) - win, stride):
            j = i + win
            if bad[j + 1] - bad[i + 1] > 0:
                continue
            dl, gl = c_ds[j + 1] - c_ds[i + 1], c_gs[j + 1] - c_gs[i + 1]
            dh, gh = c_dth[j + 1] - c_dth[i + 1], c_gth[j + 1] - c_gth[i + 1]
            num_d += gl * dl; den_d += dl * dl
            num_h += gh * dh; den_h += dh * dh
    return num_d / den_d, num_h / den_h


def dr_calibrated(run: Run, k, wheel_base, angular_sign=1.0):
    ds, dth = _steps(run, wheel_base, angular_sign)
    return integrate(k[0] * ds, k[1] * dth)


def baseline_poses(run: Run, cfg):
    """Dead-reckoned poses of the backbone that the CNN corrects (cfg.baseline)."""
    if cfg.baseline == "rotation":
        return dr_rotation_heading(run)
    return dr_wheels(run, cfg.wheel_base)
