"""One figure with every run: OptiTrack vs. the four methods (leave-one-trial-out models)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from deadreckon.config import load_config
from deadreckon.evaluate import _align, evaluate_fold
from deadreckon.model import ResidualCNN
from deadreckon.train import load_runs, trial_folds

model_dir = sys.argv[1] if len(sys.argv) > 1 else "runs/wheels_s0"
cfg = load_config("config.yaml")
runs = {r.name: r for r in load_runs(cfg)}
kinds = ["straight", "square", "random"]
fig, axes = plt.subplots(3, 5, figsize=(22, 13))
for ax in axes.flat:
    ax.axis("off")
style = {"dr_wheels": ("tab:red", "wheel DR"), "cnn": ("tab:blue", "CNN")}
for train_names, test_names in trial_folds(list(runs)):
    trial = test_names[0].split("_")[0]
    model = ResidualCNN()
    model.load_state_dict(torch.load(f"{model_dir}/fold_{trial}.pt"))
    model.eval()
    for rows, run, idx, traj, gt in evaluate_fold(model, [runs[n] for n in test_names],
                                                  [runs[n] for n in train_names], cfg):
        ax = axes[kinds.index(run.name.split("_")[1]), int(trial[-2:]) - 1]
        ax.axis("on")
        ax.plot(*gt[:, :2].T, "k", lw=2.5, label="OptiTrack")
        for m, (c, lab) in style.items():
            ax.plot(*_align(traj[m][:, :2], gt[:, :2]).T, color=c, lw=1.6, label=lab)
        ate = {r["method"]: r["ate_m"] for r in rows}
        ax.set_aspect("equal")
        ax.set_title(f"{run.name}\nwheel DR {ate['dr_wheels']:.2f} m  |  CNN {ate['cnn']:.2f} m", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        if run.name == "trial01_straight":
            ax.legend(fontsize=9, loc="upper left")
fig.suptitle("RB23 trajectories: OptiTrack vs. dead reckoning and CNN correction (ATE in titles)", fontsize=15)
fig.tight_layout()
out = f"{model_dir}/all_trajectories_simple.png"
fig.savefig(out, dpi=90)
print(out)
