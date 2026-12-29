import numpy as np
import torch

from deadreckon.config import Config, load_config
from deadreckon.odometry import integrate
from helpers import make_run

NAMES = [f"trial0{i}_{k}" for i in range(1, 6) for k in ("straight", "square")] + \
        [f"trial0{i}_random" for i in range(1, 4)]


def test_type_folds_hold_out_whole_trajectory_types():
    from deadreckon.train import type_folds
    folds = type_folds(NAMES)
    assert len(folds) == 3
    for train, test in folds:
        kinds_test = {n.split("_")[1] for n in test}
        assert len(kinds_test) == 1 and not kinds_test & {n.split("_")[1] for n in train}
        assert len(train) + len(test) == len(NAMES)


def test_drop_channels_zeroes_inputs_in_windows_and_in_correction():
    from deadreckon.evaluate import correct_trajectory
    from deadreckon.windows import make_windows
    n = 100
    s = np.cumsum(np.full(n, 0.03))
    run = make_run(s, s, pitch=np.ones(n), cmd=np.tile([0.3, 0.1], (n, 1)))
    cfg = Config(bags_dir="x", drop_channels=(3, 4))
    X, _, _ = make_windows(run, cfg)
    assert np.all(X[:, 3] == 0) and np.all(X[:, 4] == 0) and np.any(X[:, 5] != 0)
    seen = []

    class Spy:
        def predict(self, x):
            seen.append(x.clone()); z = torch.zeros(len(x), 3); return z, z
    correct_trajectory(Spy(), run, cfg)
    assert torch.all(seen[0][:, [3, 4]] == 0) and torch.any(seen[0][:, 5] != 0)


def test_load_config_reads_drop_channels_list(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("bags_dir: x\ndrop_channels: [4, 5]\n")
    assert load_config(str(p)).drop_channels == (4, 5)


def test_tune_fusion_recovers_distance_scale_and_trusts_rotation():
    from deadreckon.baselines import dr_fusion, tune_fusion
    cfg = Config(bags_dir="x")
    n = 200
    heading = np.arange(n) * 0.01                                            # starts at 0, like real runs
    ds_true = np.full(n, 0.03); ds_true[0] = 0.0                             # first increment is zero by construction
    gt = integrate(ds_true, np.diff(heading, prepend=heading[0]))            # true motion
    left = right = np.cumsum(ds_true * 0.8)                                  # wheels read 20% short, no turn info
    run = make_run(left, right, rot=-heading, gt_xy=gt[:, :2], gt_yaw=gt[:, 2])
    k_d, a = tune_fusion([run], cfg)
    assert abs(k_d - 1.25) < 1e-9 and a == 1.0
    est = dr_fusion(run, cfg, k_d, a)
    assert np.allclose(est[:, :2], gt[:, :2], atol=1e-6)


def test_extra_metrics_zero_for_perfect_and_scales_with_drift():
    from deadreckon.evaluate import extra_metrics
    t = np.arange(40) * 2.0
    gt = np.column_stack([1.0 * t, 0 * t, 0 * t]) + np.array([5.0, 3.0, 0.0])   # starts away from origin
    perfect = np.column_stack([1.0 * t, 0 * t, 0 * t])                          # estimate in its own start frame
    m = extra_metrics(perfect, gt, rate_hz=0.5)
    assert m["ate_start"] < 1e-9 and m["final_err"] < 1e-9 and abs(m["path_len"] - 78.0) < 1e-9
    drift = perfect.copy(); drift[:, 0] *= 1.01
    m2 = extra_metrics(drift, gt, rate_hz=0.5)
    assert abs(m2["final_err"] - 0.01 * 78.0) < 1e-9
    assert abs(m2["rpe2"] - 0.02) < 1e-9 and abs(m2["rpe8"] - 0.08) < 1e-9


def test_uncertainty_stats_on_calibrated_gaussians():
    from deadreckon.stats import uncertainty_stats
    rng = np.random.default_rng(0)
    sigma = rng.uniform(0.05, 0.5, (4000, 3))
    target = rng.normal(0, sigma)
    s = uncertainty_stats(np.zeros((4000, 3)), np.log(sigma ** 2), target)
    assert abs(s["cov1"] - 0.683) < 0.03 and abs(s["cov2"] - 0.954) < 0.02 and s["spearman"] > 0.3


def test_cluster_bootstrap_interval_covers_constant_difference():
    from deadreckon.stats import cluster_bootstrap
    d = np.full(13, -0.02)
    groups = [f"t{i % 5}" for i in range(13)]
    lo, hi = cluster_bootstrap(d, groups, n=2000, seed=0)
    assert abs(lo + 0.02) < 1e-12 and abs(hi + 0.02) < 1e-12
    d2 = np.array([0.1, 0.1, -0.1, -0.1, 0.0] * 2 + [0.0, 0.0, 0.0])
    lo2, hi2 = cluster_bootstrap(d2, groups, n=2000, seed=0)
    assert lo2 < d2.mean() < hi2 and hi2 - lo2 > 0
