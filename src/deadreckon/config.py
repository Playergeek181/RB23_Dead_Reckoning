from dataclasses import dataclass, fields

import yaml


@dataclass
class Config:
    bags_dir: str
    msg_dir: str = "data/ros2_ws/src/guardros_msgs/msg"
    rate_hz: int = 10
    window_s: float = 2.0
    stride_s: float = 0.5
    wheel_base: float = 0.08
    max_gap_s: float = 0.5
    drop_channels: tuple = ()  # input channels zeroed (ablation); indices into windows.CHANNEL_NAMES
    baseline: str = "wheels"  # dead-reckoning backbone the CNN corrects: "wheels" or "rotation"

    def __post_init__(self):
        self.drop_channels = tuple(self.drop_channels)
        if self.baseline not in ("wheels", "rotation"):
            raise ValueError(f"baseline must be 'wheels' or 'rotation', got {self.baseline!r}")


def load_config(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if "bags_dir" not in raw:
        raise ValueError("config must define 'bags_dir'")
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in raw.items() if k in known})
