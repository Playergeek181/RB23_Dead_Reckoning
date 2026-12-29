"""Figures for the paper: representative trajectories + per-trajectory-type ATE bars (3-seed means)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from deadreckon.config import load_config
from deadreckon.evaluate import _align, evaluate_fold
from deadreckon.model import ResidualCNN
from deadreckon.train import load_runs, trial_folds

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
out = "paper/figures"
os.makedirs(out, exist_ok=True)
cfg = load_config("config_rot.yaml")           # trajectories: CNN on the rotation-heading backbone, seed 0
runs = {r.name: r for r in load_runs(cfg)}
show = ["trial03_square", "trial02_random"]
style = {"dr_wheels": ("tab:red", "-", "Wheel DR"), "dr_rotation": ("tab:green", "--", "DR + rotation heading"),
         "cnn": ("tab:blue", "-", "CNN (rotation-heading residual)")}

fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65), gridspec_kw={"width_ratios": [1, 1, 1.25]})
for train_names, test_names in trial_folds(list(runs)):
    trial = test_names[0].split("_")[0]
    if not any(n in show for n in test_names):
        continue
    model = ResidualCNN(); model.load_state_dict(torch.load(f"runs/rot_s0/fold_{trial}.pt")); model.eval()
    for rows, run, idx, traj, gt in evaluate_fold(model, [runs[n] for n in test_names if n in show],
                                                  [runs[n] for n in train_names], cfg):
        ax = axes[show.index(run.name)]
        ax.plot(*gt[:, :2].T, "k", lw=2.2, label="OptiTrack")
        for m, (c, ls, lab) in style.items():
            ax.plot(*_align(traj[m][:, :2], gt[:, :2]).T, color=c, ls=ls, lw=1.1, label=lab)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ate = {r["method"]: r["ate_m"] for r in rows}
        ax.set_title(f"({'ab'[show.index(run.name)]}) {run.name.replace('_', ' ')}\nATE [m]: {ate['dr_wheels']:.2f} | {ate['dr_rotation']:.2f} | {ate['cnn']:.2f}", fontsize=7.5)
h, l = axes[0].get_legend_handles_labels()

load = lambda p: list(csv.DictReader(open(p)))
W = [load(f"runs/wheels_s{s}/metrics.csv") for s in range(3)]
R = [load(f"runs/rot_s{s}/metrics.csv") for s in range(3)]
kinds = ["straight", "square", "random"]


def per_type(sets, method, kind):
    return np.mean([[float(r["ate_m"]) for r in rows if r["method"] == method and r["run"].endswith(kind)] for rows in sets], axis=0)


bars = [("Wheel DR", "tab:red", W[:1], "dr_wheels"), ("Calibrated DR", "tab:orange", W[:1], "dr_calibrated"),
        ("DR + rotation", "tab:green", W[:1], "dr_rotation"), ("CNN (wheel residual)", "tab:purple", W, "cnn"),
        ("CNN (rotation residual)", "tab:blue", R, "cnn")]
ax = axes[2]
w = 0.16
for i, (lab, c, sets, m) in enumerate(bars):
    vals = [per_type(sets, m, k) for k in kinds]
    ax.bar(np.arange(3) + (i - 2) * w, [v.mean() for v in vals], w, yerr=[v.std(ddof=1) for v in vals],
           color=c, label=lab, capsize=1.2, error_kw={"lw": 0.5})
ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}\n(n={n})" for k, n in zip(kinds, (5, 5, 3))])
ax.set_ylabel("ATE [m]"); ax.set_title("(c) mean ATE per trajectory type", fontsize=7.5)
ax.legend(fontsize=5.5, frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.4, rect=(0, 0.07, 1, 1))
fig.legend(h, l, loc="lower left", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.02, -0.01))
fig.savefig(f"{out}/results.pdf")
print("ok")
