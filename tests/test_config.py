import pytest
from deadreckon.config import Config, load_config


def test_load_config_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("bags_dir: /data/bags\n")
    cfg = load_config(str(p))
    assert isinstance(cfg, Config)
    assert cfg.bags_dir == "/data/bags"
    assert cfg.rate_hz == 10
    assert cfg.window_s == 2.0
    assert cfg.stride_s == 0.5
    assert cfg.wheel_base == 0.08
    assert cfg.max_gap_s == 0.5


def test_load_config_missing_bags_dir_raises(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("rate_hz: 10\n")
    with pytest.raises(ValueError):
        load_config(str(p))
