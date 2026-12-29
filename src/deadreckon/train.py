"""Leave-one-trial-out training of the residual CNN."""
import argparse
import glob
import json
import os

import numpy as np
import torch

from .bags import extract_run
from .config import Config, load_config
from .model import ResidualCNN, gaussian_nll
from .sync import Run, resample_run
from .windows import make_windows

torch.set_num_threads(2)  # tiny batches: more threads is ~45x slower


def trial_of(name):
    return name.split("_")[0]


def kind_of(name):
    return name.split("_")[1]


def type_folds(names):
    """[(train, test)] holding out all runs of one trajectory type (straight/square/random)."""
    names = sorted(names)
    kinds = sorted({kind_of(n) for n in names})
    if len(kinds) < 2:
        raise ValueError("need at least 2 trajectory types")
    return [([n for n in names if kind_of(n) != k], [n for n in names if kind_of(n) == k]) for k in kinds]


def make_folds(names, mode="trial"):
    return type_folds(names) if mode == "type" else trial_folds(names)


def fold_key(test_names, mode="trial"):
    return kind_of(test_names[0]) if mode == "type" else trial_of(test_names[0])


def trial_folds(names):
    """[(train_names, test_names)] holding out all trajectories of one trial number at a time."""
    names = sorted(names)
    trials = sorted({trial_of(n) for n in names})
    if len(trials) < 3:
        raise ValueError("need at least 3 trials (train, validation, test)")
    return [([n for n in names if trial_of(n) != t], [n for n in names if trial_of(n) == t]) for t in trials]


def load_runs(cfg: Config):
    runs = []
    for bag in sorted(glob.glob(os.path.join(cfg.bags_dir, "*"))):
        if os.path.isdir(bag):
            runs.append(resample_run(extract_run(bag, cfg.msg_dir), cfg, os.path.basename(bag)))
    return runs


def _stack(runs, cfg):
    parts = [make_windows(r, cfg) for r in runs]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def train_fold(train_runs, cfg: Config, epochs=100, seed=0, patience=15, batch=64, lr=1e-3, wd=1e-3):
    """Train on `train_runs`, validating on the last trial among them. Returns (model, history)."""
    val_trial = max(trial_of(r.name) for r in train_runs)
    fit = [r for r in train_runs if trial_of(r.name) != val_trial]
    val = [r for r in train_runs if trial_of(r.name) == val_trial]
    X, y = _stack(fit, cfg)
    Xv, yv = _stack(val, cfg)
    if len(X) == 0 or len(Xv) == 0:
        raise ValueError("no training or validation windows")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ResidualCNN()
    model.set_norm(torch.tensor(X.mean(axis=(0, 2)), dtype=torch.float32),
                   torch.tensor(X.std(axis=(0, 2)), dtype=torch.float32))
    y_scale = torch.tensor(y.std(axis=0), dtype=torch.float32).clamp_min(1e-6).reshape(1, 3)
    model.y_scale.copy_(y_scale)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32) / y_scale
    Xvt, yvt = torch.tensor(Xv, dtype=torch.float32), torch.tensor(yv, dtype=torch.float32) / y_scale
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    hist, best, best_state, bad = {"train": [], "val": []}, float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(Xt))
        losses = []
        for i in range(0, len(order), batch):
            idx = torch.as_tensor(order[i:i + batch])
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = gaussian_nll(*model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            v = gaussian_nll(*model(Xvt), yvt).item()
        hist["train"].append(float(np.mean(losses)))
        hist["val"].append(v)
        if v < best:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", choices=["trial", "type"], default="trial")
    a = ap.parse_args()
    cfg = load_config(a.config)
    runs = {r.name: r for r in load_runs(cfg)}
    os.makedirs(a.out, exist_ok=True)
    for train_names, test_names in make_folds(list(runs), a.folds):
        trial = fold_key(test_names, a.folds)
        model, hist = train_fold([runs[n] for n in train_names], cfg, epochs=a.epochs, seed=a.seed)
        torch.save(model.state_dict(), os.path.join(a.out, f"fold_{trial}.pt"))
        json.dump({"history": hist, "test": test_names, "train": train_names},
                  open(os.path.join(a.out, f"fold_{trial}.json"), "w"))
        print(f"{trial}: epochs={len(hist['val'])} best_val={min(hist['val']):.3f}")


if __name__ == "__main__":
    main()
