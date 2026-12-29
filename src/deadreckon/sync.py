"""Resample a RawRun onto the 10 Hz drive_status clock and run QC checks."""
from dataclasses import dataclass

import numpy as np

from .bags import RawRun
from .config import Config


@dataclass
class Run:
    name: str
    t: np.ndarray        # (N,) s since first drive_status sample
    left: np.ndarray     # cumulative wheel distance (m)
    right: np.ndarray
    rot: np.ndarray      # unwrapped heading from drive_status (rad, sign opposite to OptiTrack yaw)
    pitch: np.ndarray
    cmd: np.ndarray      # (N,2) lin_x, ang_z (zero-order hold)
    gt_xy: np.ndarray    # (N,2) OptiTrack position (m)
    yaw_opti: np.ndarray  # (N,) unwrapped raw OptiTrack yaw
    gt_yaw: np.ndarray   # (N,) heading label in the robot's travel frame
    valid: np.ndarray    # (N,) bool
    qc_yaw_ok: bool = True


def yaw_from_quat(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _dedup(t, v):
    t, idx = np.unique(t, return_index=True)
    return t, v[idx]


def _interp(tg, t, v):
    t, v = _dedup(t, v)
    return np.stack([np.interp(tg, t, v[:, j]) for j in range(v.shape[1])], 1)


def _hold(tg, t, v):
    t, v = _dedup(t, v)
    idx = np.clip(np.searchsorted(t, tg, side="right") - 1, 0, len(t) - 1)
    return v[idx]


def circ_mean(a):
    return float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()))


def fit_yaw_offset(run: Run, rate_hz=10) -> float:
    """Constant offset so that (yaw_opti + offset) is the direction of travel while driving forward."""
    d = np.gradient(run.gt_xy, axis=0) * rate_hz
    speed = np.hypot(d[:, 0], d[:, 1])
    mask = (run.cmd[:, 0] > 0.1) & (speed > 0.05)
    if not mask.any():
        return 0.0
    travel = np.arctan2(d[mask, 1], d[mask, 0])
    return circ_mean(travel - run.yaw_opti[mask])


def qc_yaw(run: Run) -> bool:
    """OptiTrack yaw is trusted if its total turning matches the onboard heading `rotation`."""
    rot_range = np.ptp(run.rot)
    yaw_range = np.ptp(run.yaw_opti)
    if rot_range > 1.0:
        return 0.7 <= yaw_range / rot_range <= 1.4
    return yaw_range <= 1.0


def resample_run(raw: RawRun, cfg: Config, name: str) -> Run:
    td, drive = raw.drive
    td_u = np.unique(td)
    tg_abs = td_u[0] + np.arange(0, td_u[-1] - td_u[0], 1.0 / cfg.rate_hz)
    d = _interp(tg_abs, td, drive)
    cmd = _hold(tg_abs, *raw.cmd)
    to, opti = raw.opti
    yaw_raw = np.unwrap(yaw_from_quat(opti[:, 3:7]))
    xy = _interp(tg_abs, to, opti[:, :2])
    yaw = _interp(tg_abs, to, yaw_raw[:, None])[:, 0]
    idx = np.clip(np.searchsorted(td_u, tg_abs), 1, len(td_u) - 1)
    valid = (td_u[idx] - td_u[idx - 1]) <= cfg.max_gap_s
    run = Run(name=name, t=tg_abs - td_u[0], left=d[:, 2], right=d[:, 3], rot=d[:, 1], pitch=d[:, 0],
              cmd=cmd, gt_xy=xy, yaw_opti=yaw, gt_yaw=yaw.copy(), valid=valid)
    run.qc_yaw_ok = qc_yaw(run)
    offset = fit_yaw_offset(run, cfg.rate_hz)
    run.gt_yaw = np.unwrap(yaw + offset)  # QC is report-only: OptiTrack heading is always the label
    return run
