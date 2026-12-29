import numpy as np

from deadreckon.bags import RawRun
from deadreckon.config import Config
from deadreckon.sync import Run, fit_yaw_offset, qc_yaw, resample_run, yaw_from_quat

CFG = Config(bags_dir="x")


def make_raw(T=20.0, yaw_fn=lambda t: 0.0 * t, rot_fn=lambda t: 0.0 * t, vx=0.0, drive_t=None):
    td = np.arange(0, T, 0.1) if drive_t is None else drive_t
    drive = np.stack([0 * td, rot_fn(td), 0.1 * td, 0.1 * td], 1)
    tc = np.arange(0, T, 0.05)
    cmd = np.stack([np.full_like(tc, vx), 0 * tc], 1)
    to = np.arange(0, T, 1 / 180)
    yaw = yaw_fn(to)
    opti = np.stack([vx * to, 0 * to, 0 * to, 0 * to, 0 * to, np.sin(yaw / 2), np.cos(yaw / 2)], 1)
    return RawRun(drive=(td, drive), cmd=(tc, cmd), opti=(to, opti))


def test_resample_linear_signal_stays_linear():
    run = resample_run(make_raw(), CFG, "r")
    assert np.allclose(run.left, 0.1 * run.t, atol=1e-9)
    assert abs(np.diff(run.t).mean() - 0.1) < 1e-9


def test_duplicate_timestamps_do_not_crash():
    td = np.arange(0, 20, 0.1)
    td[50] = td[49]
    run = resample_run(make_raw(drive_t=td), CFG, "r")
    assert len(run.t) > 100 and np.all(np.isfinite(run.left))


def test_gap_marks_invalid():
    td = np.concatenate([np.arange(0, 8, 0.1), np.arange(9, 20, 0.1)])  # 1 s hole
    run = resample_run(make_raw(drive_t=td), CFG, "r")
    inside = (run.t > 8.3) & (run.t < 8.7)
    assert not run.valid[inside].any() and run.valid[run.t < 7].all()


def test_fit_yaw_offset_recovers_known_offset():
    run = resample_run(make_raw(yaw_fn=lambda t: 0.3 + 0 * t, vx=0.3), CFG, "r")
    # travel is along +x (angle 0), body yaw reads 0.3 -> offset -0.3 (before the offset is applied)
    assert abs(fit_yaw_offset(run) - (-0.3)) < 1e-6


def test_yaw_from_quat_matches_planar_angle():
    q = np.array([[0, 0, np.sin(0.5), np.cos(0.5)]])
    assert abs(yaw_from_quat(q)[0] - 1.0) < 1e-12


def test_qc_passes_when_rotation_is_minus_yaw_and_fails_when_yaw_is_noise():
    yaw = lambda t: 3.0 * np.sin(t / 3)
    good = resample_run(make_raw(yaw_fn=yaw, rot_fn=lambda t: -yaw(t)), CFG, "g")
    bad = resample_run(make_raw(yaw_fn=lambda t: 0.05 * np.sin(t), rot_fn=lambda t: -yaw(t)), CFG, "b")
    assert qc_yaw(good) and not qc_yaw(bad)
