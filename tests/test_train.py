import numpy as np
import pytest
import torch

from deadreckon.config import Config
from deadreckon.train import train_fold, trial_folds
from deadreckon.windows import make_windows
from helpers import synthetic_run

CFG = Config(bags_dir="x")
NAMES = [f"trial0{i}_{k}" for i in range(1, 6) for k in ("straight", "square")] + \
        [f"trial0{i}_random" for i in range(1, 4)]


def test_folds_are_disjoint_by_trial_and_cover_everything():
    folds = trial_folds(NAMES)
    assert len(folds) == 5
    all_test = []
    for train, test in folds:
        assert not set(train) & set(test)
        assert {n[:7] for n in train}.isdisjoint({n[:7] for n in test})
        assert len(train) + len(test) == len(NAMES)
        all_test += test
    assert sorted(all_test) == sorted(NAMES)


def test_folds_are_deterministic_and_need_three_trials():
    assert trial_folds(NAMES) == trial_folds(list(reversed(NAMES)))
    with pytest.raises(ValueError):
        trial_folds(["trial01_square", "trial02_square"])


def test_train_fold_reduces_validation_loss_and_uses_train_only_norm():
    runs = [synthetic_run(f"trial0{i}_square", i) for i in range(1, 5)]
    torch.manual_seed(0)
    model, hist = train_fold(runs, CFG, epochs=25, seed=0)
    assert hist["val"][-1] < hist["val"][0]
    train_runs = runs[:-1]  # last trial is held out for validation
    X = np.concatenate([make_windows(r, CFG)[0] for r in train_runs])
    assert np.allclose(model.mu.flatten().numpy(), X.mean(axis=(0, 2)), atol=1e-5)
