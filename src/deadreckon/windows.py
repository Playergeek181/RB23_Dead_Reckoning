"""Sliding windows of relative channels and residual labels."""
import numpy as np

from .config import Config
from .odometry import baseline_poses, wrap
from .sync import Run

N_CHANNELS = 6  # dL, dR, d_rot, pitch, cmd lin_x, cmd ang_z
CHANNEL_NAMES = ["dL", "dR", "d_rot", "pitch", "cmd_lin", "cmd_ang"]


def relative_motion(poses, i, j):
    """(dx, dy, dtheta) from pose i to pose j, expressed in pose i's body frame."""
    dx, dy = poses[j, 0] - poses[i, 0], poses[j, 1] - poses[i, 1]
    c, s = np.cos(poses[i, 2]), np.sin(poses[i, 2])
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(poses[j, 2] - poses[i, 2])])


def window_size(cfg: Config):
    return int(round(cfg.window_s * cfg.rate_hz))


def window_starts(run: Run, cfg: Config):
    L, stride = window_size(cfg), int(round(cfg.stride_s * cfg.rate_hz))
    n_bad = np.concatenate([[0], np.cumsum(~run.valid)])
    return [i for i in range(0, len(run.t) - L, stride) if n_bad[i + L + 1] - n_bad[i] == 0]


def channels(run: Run):
    return np.stack([np.diff(run.left, prepend=run.left[0]), np.diff(run.right, prepend=run.right[0]),
                     np.diff(run.rot, prepend=run.rot[0]), run.pitch, run.cmd[:, 0], run.cmd[:, 1]])


def apply_drop(x, cfg: Config):
    """Zero the ablated input channels (axis -2 of a (..., C, L) array)."""
    x = np.array(x, dtype=float)
    for c in cfg.drop_channels:
        x[..., c, :] = 0.0
    return x


def make_windows(run: Run, cfg: Config):
    """X (M,6,L) channels over steps i+1..i+L; y (M,3) = GT motion - dead-reckoned motion;
    dr_inc (M,3) = dead-reckoned motion. Both in the window's start body frame."""
    L = window_size(cfg)
    starts = window_starts(run, cfg)
    if not starts:
        return np.zeros((0, N_CHANNELS, L)), np.zeros((0, 3)), np.zeros((0, 3))
    dr = baseline_poses(run, cfg)
    gt = np.column_stack([run.gt_xy, run.gt_yaw])
    ch = channels(run)
    X = apply_drop(np.stack([ch[:, i + 1:i + L + 1] for i in starts]), cfg)
    inc = np.stack([relative_motion(dr, i, i + L) for i in starts])
    y = np.stack([relative_motion(gt, i, i + L) for i in starts]) - inc
    y[:, 2] = wrap(y[:, 2])
    return X, y, inc
