import os

import numpy as np
import pytest

from deadreckon.bags import extract_run, list_topics

BAG = "data/rosbags/trial01_square"
MSG = "data/ros2_ws/src/guardros_msgs/msg"
pytestmark = pytest.mark.skipif(not os.path.isdir(BAG), reason="real bag not present")


def test_list_topics_contains_drive_status():
    topics = list_topics(BAG, MSG)
    assert topics["/rb23/drive_status"] == "guardros_msgs/msg/DriveStatus"
    assert "/Robot/pose" in topics


def test_extract_run_shapes_and_order():
    raw = extract_run(BAG, MSG)
    td, drive = raw.drive
    assert drive.shape == (len(td), 4) and 500 < len(td) < 540
    tc, cmd = raw.cmd
    assert cmd.shape == (len(tc), 2) and len(tc) > 1000
    to, opti = raw.opti
    assert opti.shape == (len(to), 7) and len(to) > 9000
    for t in (td, tc, to):
        assert np.all(np.diff(t) >= 0)
    # drive_status columns: pitch, rotation, left, right; first wheel sample ~ -0.16 m
    assert abs(drive[0, 2] - (-0.16)) < 0.02


def test_missing_topic_error_lists_available():
    with pytest.raises(KeyError) as e:
        extract_run(BAG, MSG, topics={"drive": "/nope", "cmd": "/rb23/cmd_vel", "opti": "/Robot/pose"})
    assert "/nope" in str(e.value) and "/rb23/drive_status" in str(e.value)
