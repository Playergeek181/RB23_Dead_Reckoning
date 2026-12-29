\newpage

---
title: "RB23 DEAD-RECKONING PROCESSING PIPELINE"
subtitle: "Documentation and Reproducibility Guide"
author: "Denis Mosconi | denis.mosconi@ifsp.edu.br"
date: "July 2026"
version: "1.0"
---

\newpage

# 1. Overview

This repository provides the processing pipeline used to reconstruct, synchronize, compare, and quantitatively evaluate the encoder-based dead-reckoning performance of the GuardBot RollerBot 23 (RB23).

Starting from ROS 2 bags, the pipeline:

1. extracts the wheel-encoder telemetry published by the robot;
2. extracts the OptiTrack ground-truth pose;
3. reconstructs the dead-reckoning trajectory using a differential-drive kinematic model;
4. synchronizes and spatially aligns the estimated and reference trajectories;
5. computes pointwise localization errors;
6. calculates the quantitative metrics reported in the accompanying scientific publication.

The scripts are designed to process all experimental trials in a consistent and reproducible manner.

---

# 2. Pipeline Overview

```text
ROS 2 bags
    │
    ├── extract_drive_status.py
    │       │
    │       ▼
    │   *_drive_status.csv
    │       │
    │       ▼
    │   reconstruct_dead_reckoning.py
    │       │
    │       ▼
    │   *_dead_reckoning.csv
    │
    └── extract_robot_pose.py
            │
            ▼
        *_robot_pose.csv

*_dead_reckoning.csv + *_robot_pose.csv
            │
            ▼
    compare_trajectories.py
            │
            ▼
        *_comparison.csv
            │
            ▼
    compute_statistics.py
            │
            ├── master_statistics.csv
            └── summary_statistics.csv
```

For batch execution, `process_all_bags.sh` runs the extraction, reconstruction, and trajectory-comparison stages for every ROS 2 bag stored in the dataset directory.

---

# 3. Repository Organization

The recommended repository structure is:

```text
rb23-dead-reckoning/
├── rosbags/
│   ├── trial01_straight/
│   ├── trial02_straight/
│   ├── trial01_square/
│   ├── trial01_random/
│   └── ...
│
├── processed_data/
│   ├── *_drive_status.csv
│   ├── *_robot_pose.csv
│   ├── *_dead_reckoning.csv
│   └── *_comparison.csv
│
├── figures/
│   ├── *_drive_status.png
│   ├── *_robot_pose.png
│   ├── *_dead_reckoning.png
│   └── *_comparison.png
│
├── statistics/
│   ├── master_statistics.csv
│   └── summary_statistics.csv
│
├── scripts/
│   ├── extract_drive_status.py
│   ├── extract_robot_pose.py
│   ├── reconstruct_dead_reckoning.py
│   ├── compare_trajectories.py
│   ├── compute_statistics.py
│   └── process_all_bags.sh
│
├── PIPELINE.md
├── README.md
├── requirements.txt
└── LICENSE
```

Backup directories, temporary development files, copied scripts, exploratory outputs, and local notes should not be included in the public repository.

---

# 4. Naming Convention

Each experiment must follow the naming pattern:

```text
trialNN_trajectory
```

where:

- `NN` is the trial number;
- `trajectory` is one of:
  - `straight`
  - `square`
  - `random`

Examples:

```text
trial01_straight
trial05_square
trial03_random
```

The same experiment prefix must be preserved in every generated file.

Example:

```text
trial01_straight_drive_status.csv
trial01_straight_robot_pose.csv
trial01_straight_dead_reckoning.csv
trial01_straight_comparison.csv
```

This naming convention is required by `compute_statistics.py`.

---

# 5. Processing Scripts

## 5.1 `extract_drive_status.py`

### Purpose

Extract the RB23 wheel-encoder telemetry and onboard orientation signals published in the ROS 2 topic:

```text
/rb23/drive_status
```

The script preserves the global ROS bag time reference so that the extracted encoder data can later be synchronized with the OptiTrack measurements.

### Input

A ROS 2 bag directory containing the topic `/rb23/drive_status`.

### Output

#### CSV

```text
processed_data/<experiment>_drive_status.csv
```

Main columns:

| Column | Description |
|---|---|
| `bag_timestamp_ns` | Original ROS bag timestamp in nanoseconds |
| `bag_time_sec` | Time relative to the first message recorded in the bag |
| `time_from_topic_start_sec` | Time relative to the first `/rb23/drive_status` message |
| `time_sec` | Alias of `bag_time_sec` |
| `motor_left_m` | Accumulated left-wheel displacement |
| `motor_right_m` | Accumulated right-wheel displacement |
| `motor_left_relative_m` | Left-wheel displacement relative to the first sample |
| `motor_right_relative_m` | Right-wheel displacement relative to the first sample |
| `encoder_difference_m` | Difference between right- and left-wheel displacement |
| `encoder_mean_m` | Mean accumulated displacement of both wheels |
| `pitch` | Onboard pitch signal |
| `rotation` | Onboard rotation signal |

#### Figure

```text
figures/<experiment>_drive_status.png
```

The diagnostic figure contains:

- relative accumulated wheel displacements;
- accumulated difference between wheel displacements;
- onboard `pitch` and `rotation` signals.

#### Terminal summary

The script also reports:

- number of messages;
- topic duration;
- mean and median sampling frequency;
- initial encoder offsets;
- observed signal ranges.

### Dependencies

- Python 3
- ROS 2 Humble
- `rosbag2_py`
- `rclpy`
- `rosidl_runtime_py`
- NumPy
- Matplotlib

### Command

```bash
python3 scripts/extract_drive_status.py \
    --bag rosbags/trial01_straight \
    --output-prefix trial01_straight
```

### Pipeline Stage

Raw ROS 2 bag → encoder telemetry CSV.

### Remarks

- The encoders provide accumulated linear wheel displacements in meters.
- The script resets both encoder signals relative to the first sample of each bag.
- This reset does not modify the incremental displacement between consecutive samples.
- The global ROS bag time reference is preserved for synchronization.

---

## 5.2 `extract_robot_pose.py`

### Purpose

Extract the RB23 ground-truth pose measured by the OptiTrack motion-capture system and published in:

```text
/Robot/pose
```

The script converts quaternion orientation to Euler angles and preserves the global ROS bag time reference.

### Input

A ROS 2 bag directory containing `/Robot/pose`.

### Output

#### CSV

```text
processed_data/<experiment>_robot_pose.csv
```

Main columns:

| Column | Description |
|---|---|
| `bag_timestamp_ns` | Original ROS bag timestamp |
| `bag_time_sec` | Time relative to the first message recorded in the bag |
| `time_from_topic_start_sec` | Time relative to the first `/Robot/pose` message |
| `time_sec` | Alias of `bag_time_sec` |
| `position_x_m` | OptiTrack X position |
| `position_y_m` | OptiTrack Y position |
| `position_z_m` | OptiTrack Z position |
| `relative_x_m` | X position relative to the first pose |
| `relative_y_m` | Y position relative to the first pose |
| `relative_z_m` | Z position relative to the first pose |
| `quaternion_x` | Quaternion X component |
| `quaternion_y` | Quaternion Y component |
| `quaternion_z` | Quaternion Z component |
| `quaternion_w` | Quaternion W component |
| `roll_rad` | Roll angle |
| `pitch_rad` | Pitch angle |
| `yaw_rad` | Yaw angle |
| `roll_unwrapped_rad` | Unwrapped roll angle |
| `pitch_unwrapped_rad` | Unwrapped pitch angle |
| `yaw_unwrapped_rad` | Unwrapped yaw angle |

#### Figure

```text
figures/<experiment>_robot_pose.png
```

The diagnostic figure contains:

- trajectories in the XY, XZ, and YZ planes;
- relative position components over time;
- Euler angles;
- unwrapped Euler angles.

#### Terminal summary

The script reports:

- number of messages;
- topic duration;
- mean acquisition frequency;
- spatial amplitudes;
- initial and final orientation.

### Dependencies

- Python 3
- ROS 2 Humble
- `rosbag2_py`
- `rclpy`
- `rosidl_runtime_py`
- NumPy
- Matplotlib

### Command

```bash
python3 scripts/extract_robot_pose.py \
    --bag rosbags/trial01_straight \
    --output-prefix trial01_straight
```

### Pipeline Stage

Raw ROS 2 bag → OptiTrack ground-truth CSV.

### Remarks

- The quaternion is normalized before conversion to Euler angles.
- `numpy.unwrap` is applied to reduce artificial discontinuities at ±π.
- The script preserves both absolute position and position relative to the first pose.
- The global bag timestamp is used later for temporal synchronization.

---

## 5.3 `reconstruct_dead_reckoning.py`

### Purpose

Reconstruct the RB23 planar trajectory from the accumulated left- and right-wheel displacements.

The robot is modeled as a differential-drive platform.

### Input

```text
processed_data/<experiment>_drive_status.csv
```

The script preferentially reads:

```text
motor_left_relative_m
motor_right_relative_m
```

For backward compatibility, it can also read the absolute encoder columns and internally subtract their initial values.

### Kinematic Model

For each sample `k`:

```text
ΔsL(k) = sL(k) - sL(k-1)

ΔsR(k) = sR(k) - sR(k-1)

Δs(k) = [ΔsR(k) + ΔsL(k)] / 2

Δθ(k) = [ΔsR(k) - ΔsL(k)] / b

θmid(k) = θ(k-1) + Δθ(k)/2

x(k) = x(k-1) + Δs(k) cos[θmid(k)]

y(k) = y(k-1) + Δs(k) sin[θmid(k)]

θ(k) = θ(k-1) + Δθ(k)
```

where `b` is the effective wheel separation, with default value:

```text
b = 0.08 m
```

### Output

#### CSV

```text
processed_data/<experiment>_dead_reckoning.csv
```

Main columns:

| Column | Description |
|---|---|
| `bag_timestamp_ns` | Original ROS bag timestamp |
| `bag_time_sec` | Global bag-relative time |
| `time_from_topic_start_sec` | Time relative to the encoder topic start |
| `time_sec` | Alias of `bag_time_sec` |
| `delta_time_sec` | Sampling interval |
| `motor_left_relative_m` | Relative left-wheel displacement |
| `motor_right_relative_m` | Relative right-wheel displacement |
| `delta_s_left_m` | Incremental left-wheel displacement |
| `delta_s_right_m` | Incremental right-wheel displacement |
| `delta_s_center_m` | Incremental robot-center displacement |
| `delta_theta_rad` | Incremental heading variation |
| `midpoint_theta_rad` | Midpoint orientation used for integration |
| `x_dead_reckoning_m` | Reconstructed X position |
| `y_dead_reckoning_m` | Reconstructed Y position |
| `theta_dead_reckoning_rad` | Reconstructed heading |
| `cumulative_path_length_m` | Accumulated estimated path length |

#### Figure

```text
figures/<experiment>_dead_reckoning.png
```

The diagnostic figure contains:

- reconstructed trajectory in the XY plane;
- X and Y position components over time;
- reconstructed orientation;
- incremental wheel and center displacements.

#### Terminal summary

The script reports:

- number of samples;
- experiment duration;
- encoder source;
- wheel separation;
- angular-sign convention;
- initial and final pose;
- accumulated path length;
- net displacement.

### Dependencies

- Python 3
- NumPy
- Matplotlib

### Command

```bash
python3 scripts/reconstruct_dead_reckoning.py \
    --input processed_data/trial01_straight_drive_status.csv \
    --output-prefix trial01_straight \
    --wheel-base 0.08
```

### Pipeline Stage

Encoder telemetry CSV → reconstructed dead-reckoning trajectory.

### Remarks

- The default initial pose is `x0 = 0 m`, `y0 = 0 m`, and `θ0 = 0 rad`.
- The default angular convention is `Δθ = (ΔsR - ΔsL) / b`.
- The midpoint orientation is used to improve integration accuracy during curved motion.
- The cumulative path length is computed from the absolute center-displacement increments.

---

## 5.4 `compare_trajectories.py`

### Purpose

Temporally synchronize, spatially align, and compare the dead-reckoning trajectory with the OptiTrack ground-truth trajectory.

### Inputs

#### Dead-reckoning trajectory

```text
processed_data/<experiment>_dead_reckoning.csv
```

#### OptiTrack trajectory

```text
processed_data/<experiment>_robot_pose.csv
```

### Processing Operations

The script performs the following operations:

1. determines the common temporal interval between both data sources;
2. selects the dead-reckoning samples within this interval;
3. interpolates the OptiTrack data at the dead-reckoning timestamps;
4. translates both trajectories to a common initial origin;
5. rotates the OptiTrack trajectory to the initial physical longitudinal axis of the robot;
6. normalizes both orientations relative to their initial values;
7. computes pointwise position and heading errors.

The dead-reckoning timestamps are used as the comparison time grid.

### Output

#### CSV

```text
processed_data/<experiment>_comparison.csv
```

Main columns:

| Column | Description |
|---|---|
| `bag_time_sec` | Absolute time relative to the ROS bag start |
| `time_sec` | Time relative to the common comparison interval |
| `dead_reckoning_x_m` | Aligned dead-reckoning X position |
| `dead_reckoning_y_m` | Aligned dead-reckoning Y position |
| `dead_reckoning_theta_rad` | Relative dead-reckoning heading |
| `optitrack_x_m` | Aligned OptiTrack X position |
| `optitrack_y_m` | Aligned OptiTrack Y position |
| `optitrack_theta_rad` | Relative OptiTrack heading |
| `error_x_m` | Pointwise X error |
| `error_y_m` | Pointwise Y error |
| `position_error_m` | Euclidean planar position error |
| `heading_error_rad` | Wrapped heading error |

#### Figure

```text
figures/<experiment>_comparison.png
```

The diagnostic figure contains:

- synchronized OptiTrack and dead-reckoning trajectories;
- X and Y components over time;
- relative orientations;
- pointwise position and heading errors.

#### Terminal summary

The script reports:

- common temporal interval;
- number of compared samples;
- initial OptiTrack yaw;
- applied longitudinal heading offset;
- aligned final poses.

### Dependencies

- Python 3
- NumPy
- Matplotlib

### Command

```bash
python3 scripts/compare_trajectories.py \
    --dead-reckoning processed_data/trial01_straight_dead_reckoning.csv \
    --optitrack processed_data/trial01_straight_robot_pose.csv \
    --output-prefix trial01_straight \
    --gt-heading-offset 3.141592653589793
```

### Pipeline Stage

Dead-reckoning trajectory + OptiTrack trajectory → synchronized trajectories and pointwise errors.

### Remarks

- Both trajectories are translated to a common initial position.
- The ground-truth trajectory is rotated using the initial OptiTrack heading and a constant longitudinal-axis offset.
- The default initial-orientation averaging window is 0.50 s.
- Heading errors are wrapped to the interval `[-π, π)`.
- The script does not independently detect the beginning of robot motion.
- Synchronization is based on the global time reference preserved from the ROS 2 bag.

---

## 5.5 `compute_statistics.py`

### Purpose

Compute the quantitative localization metrics for every processed experiment.

The script automatically searches for:

```text
processed_data/*_comparison.csv
processed_data/*_dead_reckoning.csv
```

Files are matched by their common experiment prefix.

### Inputs

- all `*_comparison.csv` files;
- the corresponding `*_dead_reckoning.csv` files.

### Output

#### Master table

```text
statistics/master_statistics.csv
```

Contains one row per experiment.

#### Summary table

```text
statistics/summary_statistics.csv
```

Contains aggregated statistics by trajectory type:

- number of trials;
- mean;
- sample standard deviation;
- minimum;
- maximum.

### Metrics Computed

#### Position

- mean absolute error;
- root mean square error;
- median error;
- sample standard deviation;
- 90th percentile;
- 95th percentile;
- maximum error;
- final position error;
- componentwise X and Y errors.

#### Heading

- mean absolute heading error;
- root mean square heading error;
- median absolute heading error;
- sample standard deviation;
- 95th percentile;
- maximum heading error;
- final signed heading error;
- final absolute heading error.

Heading metrics are reported in radians and, where applicable, degrees.

#### Normalized Metrics

- position error per traveled meter;
- position error as a percentage of traveled distance;
- position error per second;
- heading error per traveled meter.

### Dependencies

- Python 3
- NumPy

### Command

```bash
python3 scripts/compute_statistics.py \
    --processed-dir processed_data \
    --output-dir statistics
```

### Pipeline Stage

Processed comparison files → statistical tables.

### Remarks

- The script does not automatically exclude any trial.
- Every valid experiment found in the input directory is included.
- Experiment names must follow the expected naming convention.
- The sample standard deviation is calculated using `N - 1` degrees of freedom.
- The current implementation obtains the cumulative path length from the reconstructed dead-reckoning trajectory.

---

# 6. Batch Processing

## `process_all_bags.sh`

### Purpose

Automatically execute the main preprocessing pipeline for every ROS 2 bag.

For each bag, the script runs:

```text
extract_drive_status.py
        ↓
extract_robot_pose.py
        ↓
reconstruct_dead_reckoning.py
        ↓
compare_trajectories.py
```

### Inputs

All ROS 2 bag directories stored in:

```text
rosbags/
```

Each valid bag directory must contain `metadata.yaml`.

### Outputs

For every experiment:

```text
processed_data/<experiment>_drive_status.csv
processed_data/<experiment>_robot_pose.csv
processed_data/<experiment>_dead_reckoning.csv
processed_data/<experiment>_comparison.csv
```

and:

```text
figures/<experiment>_drive_status.png
figures/<experiment>_robot_pose.png
figures/<experiment>_dead_reckoning.png
figures/<experiment>_comparison.png
```

### Default Parameters

```text
wheel base = 0.08 m
OptiTrack longitudinal heading offset = π rad
```

### Command

```bash
chmod +x scripts/process_all_bags.sh
./scripts/process_all_bags.sh
```

### Remarks

- The current local version contains absolute filesystem paths.
- Before public release, these paths should be replaced with paths derived from the script location or repository root.
- The ROS 2 Humble environment and the GuardROS workspace must be sourced before processing.
- A failure in one bag is reported without deleting previously generated results.

---

# 7. Software Environment

The pipeline was developed using:

- Ubuntu Linux;
- ROS 2 Humble;
- Python 3;
- NumPy;
- Matplotlib;
- ROS 2 Python bag-reading libraries.

The ROS 2 environment must be loaded before running scripts that access ROS bags.

Example:

```bash
source /opt/ros/humble/setup.bash
source /path/to/guardros_ws/install/setup.bash
```

The second command is required because the bag contains GuardROS message types that must be available for deserialization.

---

# 8. Reproducing the Paper Results

## 8.1 Clone the Repository

```bash
git clone <repository-url>
cd rb23-dead-reckoning
```

## 8.2 Install Python Dependencies

```bash
python3 -m pip install -r requirements.txt
```

ROS 2 packages should be installed through the system package manager and must match the ROS 2 distribution used to record and process the bags.

## 8.3 Load the ROS 2 Environment
From the repository root, build and source the minimal ROS 2 workspace containing the custom GuardROS message definitions (First time running):

```bash
source /opt/ros/humble/setup.bash

cd ros2_ws
colcon build
source install/setup.bash
cd ..
```

For future executions, it is not necessary to run `colcon build`; simply sourcing the workspace is sufficient:
```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
```

## 8.4 Place the Experimental Bags

The ROS 2 bags must be stored under:

```text
rosbags/
```

Expected experiments:

```text
rosbags/
├── trial01_straight/
├── trial02_straight/
├── trial03_straight/
├── trial04_straight/
├── trial05_straight/
├── trial01_square/
├── trial02_square/
├── trial03_square/
├── trial04_square/
├── trial05_square/
├── trial01_random/
├── trial02_random/
└── trial03_random/
```

## 8.5 Run the Complete Preprocessing Pipeline

```bash
./scripts/process_all_bags.sh
```

This command generates the processed CSV files and diagnostic figures for all experiments.

## 8.6 Compute the Statistical Tables

```bash
python3 scripts/compute_statistics.py \
    --processed-dir processed_data \
    --output-dir statistics
```

## 8.7 Expected Final Outputs

```text
statistics/master_statistics.csv
statistics/summary_statistics.csv
```

These files contain the quantitative values used to prepare the tables and discussion in the accompanying paper.

---

# 9. Step-by-Step Execution for a Single Experiment

```bash
python3 scripts/extract_drive_status.py \
    --bag rosbags/trial01_straight \
    --output-prefix trial01_straight
```

```bash
python3 scripts/extract_robot_pose.py \
    --bag rosbags/trial01_straight \
    --output-prefix trial01_straight
```

```bash
python3 scripts/reconstruct_dead_reckoning.py \
    --input processed_data/trial01_straight_drive_status.csv \
    --output-prefix trial01_straight \
    --wheel-base 0.08
```

```bash
python3 scripts/compare_trajectories.py \
    --dead-reckoning processed_data/trial01_straight_dead_reckoning.csv \
    --optitrack processed_data/trial01_straight_robot_pose.csv \
    --output-prefix trial01_straight \
    --gt-heading-offset 3.141592653589793
```

After all experiments have been processed:

```bash
python3 scripts/compute_statistics.py \
    --processed-dir processed_data \
    --output-dir statistics
```

---

# 10. Relationship Between Generated Files and Scientific Results

| Generated file | Scientific purpose |
|---|---|
| `*_drive_status.csv` | Source wheel-encoder telemetry |
| `*_robot_pose.csv` | OptiTrack ground-truth pose |
| `*_dead_reckoning.csv` | Reconstructed estimated trajectory |
| `*_comparison.csv` | Synchronized trajectories and pointwise errors |
| `master_statistics.csv` | Complete metrics for every trial |
| `summary_statistics.csv` | Aggregated metrics by trajectory type |
| `*_comparison.png` | Qualitative inspection of trajectory divergence |
| Other diagnostic PNG files | Verification of intermediate processing stages |

The principal reproducibility outputs are:

```text
*_comparison.csv
master_statistics.csv
summary_statistics.csv
```

The remaining files support traceability and diagnostic verification.

---

# 11. Assumptions and Limitations

The processing pipeline adopts the following assumptions:

1. The RB23 is represented by a planar differential-drive kinematic model.
2. The effective wheel separation is `0.08 m`.
3. The wheel encoders provide accumulated linear displacement in meters.
4. Both trajectories are expressed relative to a common initial position before comparison.
5. The OptiTrack trajectory is rotated to the initial physical longitudinal axis of the robot.
6. The OptiTrack heading offset is constant throughout each experiment.
7. Temporal synchronization is based on ROS bag recording timestamps.
8. OptiTrack data are interpolated at the dead-reckoning timestamps.
9. No independent movement-onset detection is applied.
10. No automatic experiment exclusion is performed.
11. Diagnostic figures are generated for verification and are not necessarily publication-ready.
12. The reported results depend on the recorded topics, message definitions, calibration parameters, and coordinate-frame conventions used during the experimental campaign.

---

# 12. Reproducibility Check

Before publishing a release, the repository should be tested in a clean environment.

Recommended procedure:

1. clone the repository into a new directory;
2. install only the documented dependencies;
3. source ROS 2 Humble and the GuardROS workspace;
4. place the experimental bags in `rosbags/`;
5. execute `process_all_bags.sh`;
6. execute `compute_statistics.py`;
7. confirm that all expected CSV and PNG files are regenerated;
8. compare the regenerated statistical tables with the archived reference results.

A release should be considered reproducible only when this procedure succeeds without undocumented manual modifications.

---

# 13. Citation

When using this dataset or processing pipeline, please cite the associated publication:

```text
D. Mosconi, J. A. Marsicano, and M. Becker,
"Experimental Characterization of Dead-Reckoning Accuracy
in a Commercial Spherical Mobile Robot,"
Brazilian Symposium on Robotics, 2026.
```

The final bibliographic information should be updated after publication.
