"""Small statistics helpers: uncertainty calibration and a trial-clustered bootstrap."""
import numpy as np
from scipy.stats import spearmanr


def uncertainty_stats(mean, log_var, target):
    """Coverage of +-1 and +-2 predicted sigma and Spearman correlation of sigma with |error| (all components)."""
    err = np.asarray(target) - np.asarray(mean)
    sigma = np.exp(0.5 * np.asarray(log_var))
    z = np.abs(err / sigma)
    return {"cov1": float(np.mean(z < 1)), "cov2": float(np.mean(z < 2)),
            "spearman": float(spearmanr(sigma.ravel(), np.abs(err).ravel())[0])}


def cluster_bootstrap(diffs, groups, n=20000, seed=0):
    """95% interval of the mean paired difference, resampling whole groups (e.g. trials) with replacement."""
    diffs, groups = np.asarray(diffs, float), np.asarray(groups)
    keys = sorted(set(groups))
    members = [diffs[groups == k] for k in keys]
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        means[i] = np.concatenate([members[j] for j in pick]).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
