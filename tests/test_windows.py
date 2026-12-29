import numpy as np

from deadreckon.config import Config
from deadreckon.odometry import dr_wheels
from deadreckon.windows import make_windows, relative_motion, window_starts
from helpers import make_run

CFG = Config(bags_dir="x")  # 10 Hz, window 2.0 s -> 20 steps, stride 0.5 s -> 5 steps


def wavy_run(n=100, **kw):
    s = np.cumsum(np.full(n, 0.03))
    d = 0.01 * np.sin(np.arange(n) / 7)
    return make_run(s - d, s + d, **kw)


def test_relative_motion_is_in_start_body_frame():
    poses = np.array([[1.0, 0.0, np.pi / 2], [1.0, 2.0, np.pi / 2]])
    assert np.allclose(relative_motion(poses, 0, 1), [2.0, 0.0, 0.0], atol=1e-12)


def test_dtheta_wraps_to_short_way():
    poses = np.array([[0, 0, 3.1], [0, 0, -3.1]])
    assert abs(relative_motion(poses, 0, 1)[2] - (2 * np.pi - 6.2)) < 1e-12


def test_perfect_baseline_gives_zero_residual():
    run = wavy_run()
    dr = dr_wheels(run, CFG.wheel_base)
    run = wavy_run(gt_xy=dr[:, :2], gt_yaw=dr[:, 2])
    X, y, inc = make_windows(run, CFG)
    assert len(y) > 5 and np.allclose(y, 0, atol=1e-9) and np.abs(inc).sum() > 0


def test_shapes_and_channels():
    run = wavy_run(pitch=np.linspace(0, 1, 100), cmd=np.tile([0.3, 0.1], (100, 1)))
    X, y, inc = make_windows(run, CFG)
    starts = window_starts(run, CFG)
    assert X.shape == (len(starts), 6, 20) and y.shape == (len(starts), 3) and inc.shape == y.shape
    i = starts[2]
    assert np.allclose(X[2, 0], np.diff(run.left)[i:i + 20])      # dL
    assert np.allclose(X[2, 3], run.pitch[i + 1:i + 21])          # pitch
    assert np.allclose(X[2, 4], 0.3) and np.allclose(X[2, 5], 0.1)  # cmd


def test_run_shorter_than_window_gives_zero_windows():
    X, y, inc = make_windows(wavy_run(n=10), CFG)
    assert X.shape == (0, 6, 20) and y.shape == (0, 3) and inc.shape == (0, 3)


def test_invalid_samples_drop_overlapping_windows():
    run = wavy_run()
    n_all = len(window_starts(run, CFG))
    run.valid[50] = False
    starts = window_starts(run, CFG)
    assert len(starts) < n_all
    assert all(not (s <= 50 <= s + 20) for s in starts)


def test_rotation_baseline_labels_use_rotation_heading():
    from deadreckon.odometry import dr_rotation_heading
    n = 100
    s = np.cumsum(np.full(n, 0.03))
    rot = -np.cumsum(np.full(n, 0.02))          # heading = -rot, turning left
    run = make_run(s, s, rot=rot)
    dr = dr_rotation_heading(run)
    run = make_run(s, s, rot=rot, gt_xy=dr[:, :2], gt_yaw=dr[:, 2])
    cfg = Config(bags_dir="x", baseline="rotation")
    _, y_rot, inc_rot = make_windows(run, cfg)
    _, y_whl, _ = make_windows(run, Config(bags_dir="x"))
    assert np.allclose(y_rot, 0, atol=1e-9) and np.abs(y_whl).max() > 1e-3 and np.abs(inc_rot[:, 2]).max() > 0
