import numpy as np

from deadreckon.odometry import dr_calibrated, dr_rotation_heading, dr_wheels, fit_calibration
from helpers import make_run

B = 0.08


def test_straight_line():
    s = np.arange(21) * 0.05  # 1 m total, equal wheels
    p = dr_wheels(make_run(s, s), B)
    assert np.allclose(p[-1], [1.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(p[0], [0, 0, 0])


def test_pure_rotation_from_wheel_difference():
    n = 21
    right = np.linspace(0, 0.04, n)       # +0.04 m right, -0.04 m left, b=0.08 -> 1 rad
    p = dr_wheels(make_run(-right, right), B)
    assert abs(p[-1, 2] - 1.0) < 1e-9 and np.allclose(p[-1, :2], 0, atol=1e-9)


def test_angular_sign_flips_heading():
    right = np.linspace(0, 0.04, 21)
    p = dr_wheels(make_run(-right, right), B, angular_sign=-1.0)
    assert abs(p[-1, 2] + 1.0) < 1e-9


def test_rotation_heading_uses_minus_rotation():
    s = np.arange(21) * 0.05
    rot = -np.linspace(0, 1.0, 21)
    p = dr_rotation_heading(make_run(s, s, rot=rot))
    assert abs(p[-1, 2] - 1.0) < 1e-9


def test_calibration_recovers_scale_errors():
    n = 61
    s = np.arange(n) * 0.02
    dth_dr = np.full(n, 0.02); dth_dr[0] = 0
    right = np.cumsum(dth_dr) * B / 2 + s; left = s - np.cumsum(dth_dr) * B / 2
    run = make_run(left, right)
    dr = dr_wheels(run, B)
    # ground truth: 5% longer steps, 10% less turning
    gt_yaw = 0.9 * dr[:, 2]
    step = np.hypot(*np.diff(dr[:, :2], axis=0).T) * 1.05
    th = gt_yaw[:-1] + 0.0
    gt_xy = np.vstack([[0, 0], np.cumsum(np.stack([step * np.cos(th), step * np.sin(th)], 1), 0)])
    run = make_run(left, right, gt_xy=gt_xy, gt_yaw=gt_yaw)
    k_dist, k_head = fit_calibration([run], B)
    assert abs(k_dist - 1.05) < 0.01 and abs(k_head - 0.9) < 0.01
    cal = dr_calibrated(run, (k_dist, k_head), B)
    assert abs(cal[-1, 2] - gt_yaw[-1]) < 0.02
