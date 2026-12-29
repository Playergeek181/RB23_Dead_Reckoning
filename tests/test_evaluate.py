import numpy as np
import torch

from deadreckon.config import Config
from deadreckon.evaluate import ate, correct_trajectory, rpe
from deadreckon.odometry import dr_wheels
from helpers import synthetic_run

CFG = Config(bags_dir="x")


class ZeroModel:
    def predict(self, x):
        z = torch.zeros(len(x), 3)
        return z, z


def line(n=200, k=1.0):
    t = np.arange(n) / 10
    return np.column_stack([k * t, 0 * t, 0 * t])


def test_ate_zero_for_identical():
    p = line()
    assert ate(p, p) < 1e-9


def test_ate_invariant_to_rigid_transform():
    rng = np.random.default_rng(0)
    gt = np.cumsum(rng.normal(0, 0.05, (200, 2)), 0)
    th, t = 0.7, np.array([3.0, -2.0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    est = gt @ R.T + t
    assert ate(est, gt) < 1e-9


def test_rpe_known_scale_drift():
    assert abs(rpe(line(k=1.01), line(k=1.0), delta_s=1.0, rate_hz=10) - 0.01) < 1e-9


def test_zero_residual_model_reproduces_dead_reckoning():
    run = synthetic_run("trial01_square", 1, n=205)
    est, idx = correct_trajectory(ZeroModel(), run, CFG)
    dr = dr_wheels(run, CFG.wheel_base)
    assert len(idx) > 5 and np.allclose(est[:, :2], dr[idx, :2], atol=1e-9)
    assert np.allclose(np.sin(est[:, 2] - dr[idx, 2]), 0, atol=1e-9)


def test_zero_residual_model_reproduces_rotation_baseline():
    from deadreckon.odometry import dr_rotation_heading
    run = synthetic_run("trial01_square", 2, n=205)
    run.rot = -np.cumsum(np.full(len(run.t), 0.01))
    cfg = Config(bags_dir="x", baseline="rotation")
    est, idx = correct_trajectory(ZeroModel(), run, cfg)
    base = dr_rotation_heading(run)
    assert np.allclose(est[:, :2], base[idx, :2], atol=1e-9)
