# RB23 Dead-Reckoning Benchmark Dataset

This repository contains the complete experimental dataset, processing pipeline, and supporting resources used in the paper:

> **Experimental Characterization of Dead-Reckoning Accuracy in a Commercial Spherical Mobile Robot**

The repository provides a reproducible benchmark for evaluating encoder-based dead-reckoning algorithms using synchronized ROS 2 telemetry and OptiTrack ground-truth measurements collected from a commercial GuardBot RollerBot 23 (RB23).

---

## Repository Structure

```
.
├── plots/
│   Representative figures generated from the experiments.
│
├── processed_data/
│   Intermediate CSV files extracted from the ROS 2 bags.
│
├── rosbags/
│   Original ROS 2 bag files recorded during the experiments.
│
├── ros2_ws/
│   ROS 2 message definitions (guardros_msgs) required for reading
│   the recorded ROS bags.
│
├── scripts/
│   Processing scripts required to reproduce the experimental pipeline.
│
├── statistics/
│   Final quantitative metrics reported in the paper.
│
├── PIPELINE.md
│   Description of the complete experimental workflow.
│
└── README.md
```

---

## Experimental Dataset

The dataset contains thirteen experiments divided into three representative motion patterns:

- 5 straight-line trajectories
- 5 square trajectories
- 3 random trajectories

Each experiment includes synchronized telemetry acquired from the RB23 through GuardROS together with the corresponding OptiTrack ground-truth measurements.

---

## Processing Pipeline

The complete processing workflow is documented in `PIPELINE.md`.

Starting from the recorded ROS 2 bags, the pipeline performs:

1. Extraction of robot telemetry;
2. Dead-reckoning trajectory reconstruction;
3. Synchronization with OptiTrack ground truth;
4. Trajectory comparison;
5. Computation of localization metrics;
6. Generation of representative plots and statistical summaries.

---

## ROS 2 Messages

The recorded ROS bags use the custom message package `guardros_msgs`.

Before replaying the bags, build the workspace containing these message definitions:

```bash
cd ros2_ws
colcon build
source install/setup.bash
```

---

## Citation

If you use this dataset or processing pipeline in your research, please cite the corresponding publication.

```
Experimental Characterization of Dead-Reckoning Accuracy
in a Commercial Spherical Mobile Robot
Brazilian Robotics Symposium (SBR)
```

---

## License

This repository is intended for research and educational purposes.