# RB23 dead-reckoning correction

A small 1D CNN that corrects the dead-reckoned pose of the RB23 spherical robot
using onboard signals only. OptiTrack is used for training labels and evaluation,
never as a model input.

This folder is self-contained: code, tests, configs and the full dataset (about 160 MB).

## Layout

```
src/deadreckon/   Python package
  bags.py         read the ROS 2 bags (no ROS installation needed)
  sync.py         resample to 10 Hz, OptiTrack yaw offset and quality check
  odometry.py     dead-reckoning baselines
  baselines.py    tuned fusion baseline
  windows.py      sliding windows, input channels, residual labels
  model.py        the CNN and its loss
  train.py        cross-validated training
  evaluate.py     corrected trajectories, ATE/RPE, plots
  stats.py        bootstrap and uncertainty calibration
scripts/          seed sweeps, analyses, figures and tables
tests/            pytest suite
config*.yaml      experiment configurations
data/             dataset: bags, message definitions, original scripts and docs
```

## Setup

Requires Python 3.10+ (developed on 3.14). Run everything from this folder, because
the data paths in the configs are relative to it.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e . pytest
pytest
```

Training runs on the CPU. For the smaller CPU-only PyTorch build on Linux, first run
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Train and evaluate

```bash
python -m deadreckon.train    --config config_rot.yaml --out runs/rot_s0 --seed 0
python -m deadreckon.evaluate --config config_rot.yaml --model runs/rot_s0
```

Training writes one model per fold (`fold_<trial>.pt`) and its loss history.
Evaluation adds `metrics.csv` and a plot per run, and prints a summary.
Use the same `--config` and `--folds` for both commands.

- `--folds trial` (default): hold out all runs of one trial number at a time.
- `--folds type`: hold out one trajectory type (straight, square or random) at a time.

## Reproduce all results

Trained models are not included, so run the steps in this order:

```bash
bash scripts/run_seeds.sh                  # both backbones, 3 seeds
bash scripts/run_review_trainings.sh       # type folds and ablations, 3 seeds

python scripts/summarize_seeds.py          # per-seed and per-run summary
python scripts/review_analysis.py trial    # baselines, bootstrap, uncertainty
python scripts/review_analysis.py type     # held-out trajectory types
python scripts/review_analysis.py abl      # channel ablations
python scripts/plot_all.py runs/wheels_s0  # all trajectories in one figure
python scripts/paper_figs.py               # writes paper/figures/
python scripts/paper_tables.py             # writes paper/generated/
```

The two shell scripts use `.venv/bin/python`; set `PY=/path/to/python` to override.

## Configuration

| File | Backbone | Zeroed input |
|---|---|---|
| `config.yaml` | wheel odometry | none |
| `config_rot.yaml` | wheel distance + onboard `rotation` heading | none |
| `config_rot_nowheels.yaml` | rotation | wheel increments |
| `config_rot_norot.yaml` | rotation | heading increment |
| `config_rot_nopitch.yaml` | rotation | pitch |
| `config_rot_nocmd.yaml` | rotation | velocity commands |

Other settings and their defaults (window 2.0 s, stride 0.5 s, 10 Hz, wheel base 0.08 m)
are in `src/deadreckon/config.py`.

## Method

1. Each window has 6 channels over 20 steps: left and right wheel increments, heading
   increment, pitch, and commanded linear and angular velocity.
2. The CNN predicts the residual (dx, dy, dtheta) between OptiTrack motion and
   dead-reckoned motion over the window, plus a log-variance for each component.
3. At evaluation, corrected motions of non-overlapping windows are chained into a trajectory.

## Results

Leave-one-trial-out, mean over the 13 runs; CNN rows are also averaged over 3 seeds.
ATE is computed after rigid alignment; RPE uses a 4 s horizon. Lower is better.

| Method | ATE [m] | RPE [m] |
|---|---|---|
| Wheel dead reckoning | 0.202 | 0.075 |
| Calibrated wheel dead reckoning | 0.156 | 0.097 |
| Rotation-heading dead reckoning | 0.076 | 0.062 |
| Tuned fusion | 0.080 | 0.062 |
| CNN on wheel backbone | 0.105 | 0.044 |
| **CNN on rotation backbone** | **0.065** | **0.035** |

Most of the ATE gain over wheel odometry comes from using the onboard heading. Compared
with rotation-heading dead reckoning, the CNN clearly improves RPE (better on 13 of 13
runs), but its ATE gain is not conclusive: -0.011 m, 95% interval [-0.021, +0.002],
better on 7 of 13 runs.

## Data

13 ROS 2 bags in `data/rosbags/`, about 15 minutes in total: 5 straight, 5 square and
3 random trajectories.

| Topic | Rate | Used for |
|---|---|---|
| `/rb23/drive_status` | ~10 Hz | pitch, rotation, wheel distances |
| `/rb23/cmd_vel` | 20 Hz | commanded velocities |
| `/Robot/pose` | 180 Hz | OptiTrack ground truth |

The custom message definitions are in `data/ros2_ws/src/guardros_msgs/msg/`.

`data/` is an unmodified copy of the RB23 Dead-Reckoning Benchmark Dataset, which
accompanies *Experimental Characterization of Dead-Reckoning Accuracy in a Commercial
Spherical Mobile Robot* (Brazilian Robotics Symposium). Cite that paper if you use the
data. Its README states that it is intended for research and educational purposes; see
`data/README.md` and `data/PIPELINE.md`.
