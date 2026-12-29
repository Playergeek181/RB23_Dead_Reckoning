import numpy as np

from deadreckon.sync import Run


def make_run(left, right, rot=None, gt_xy=None, gt_yaw=None, pitch=None, cmd=None, name="syn", rate=10):
    n = len(left)
    z = np.zeros(n)
    return Run(
        name=name, t=np.arange(n) / rate, left=np.asarray(left, float), right=np.asarray(right, float),
        rot=z if rot is None else np.asarray(rot, float), pitch=z if pitch is None else pitch,
        cmd=np.zeros((n, 2)) if cmd is None else cmd,
        gt_xy=np.zeros((n, 2)) if gt_xy is None else gt_xy, yaw_opti=z if gt_yaw is None else gt_yaw,
        gt_yaw=z if gt_yaw is None else np.asarray(gt_yaw, float), valid=np.ones(n, bool))


def synthetic_run(name, seed, n=300, k_dist=1.2, k_head=0.8, wheel_base=0.08):
    """Run whose ground truth is dead reckoning with scaled distance/heading (learnable residual)."""
    from deadreckon.odometry import dr_wheels
    rng = np.random.default_rng(seed)
    s = np.cumsum(rng.uniform(0.0, 0.06, n))
    d = np.cumsum(rng.normal(0, 0.004, n))
    left, right = s - d, s + d
    base = make_run(left, right, name=name)
    dr = dr_wheels(base, wheel_base)
    steps = np.diff(dr[:, :2], axis=0, prepend=dr[:1, :2])
    gt_xy = np.cumsum(steps * k_dist, 0)
    gt_yaw = k_head * np.unwrap(dr[:, 2])
    return make_run(left, right, gt_xy=gt_xy, gt_yaw=gt_yaw, name=name)
