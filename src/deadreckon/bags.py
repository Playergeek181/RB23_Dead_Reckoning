"""Read RB23 ROS 2 bags (.db3) into plain numpy arrays."""
import glob
import os
from dataclasses import dataclass

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

DEFAULT_TOPICS = {"drive": "/rb23/drive_status", "cmd": "/rb23/cmd_vel", "opti": "/Robot/pose"}


@dataclass
class RawRun:
    drive: tuple  # (t[s], [pitch, rotation, motor_left, motor_right])
    cmd: tuple    # (t[s], [lin_x, ang_z])
    opti: tuple   # (t[s], [x, y, z, qx, qy, qz, qw])


def _typestore(msg_dir):
    ts = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    for path in sorted(glob.glob(os.path.join(msg_dir, "*.msg"))):
        name = f"guardros_msgs/msg/{os.path.basename(path)[:-4]}"
        types.update(get_types_from_msg(open(path).read(), name))
    ts.register(types)
    return ts


def list_topics(bag_dir, msg_dir):
    from pathlib import Path
    with AnyReader([Path(bag_dir)], default_typestore=_typestore(msg_dir)) as r:
        return {c.topic: c.msgtype for c in r.connections}


def extract_run(bag_dir, msg_dir, topics=None):
    from pathlib import Path
    topics = topics or DEFAULT_TOPICS
    out = {k: ([], []) for k in topics}
    with AnyReader([Path(bag_dir)], default_typestore=_typestore(msg_dir)) as r:
        available = sorted({c.topic for c in r.connections})
        for name, topic in topics.items():
            if topic not in available:
                raise KeyError(f"topic {topic!r} not in bag {bag_dir}; available: {available}")
        by_topic = {t: k for k, t in topics.items()}
        conns = [c for c in r.connections if c.topic in by_topic]
        for conn, ts, raw in r.messages(connections=conns):
            m = r.deserialize(raw, conn.msgtype)
            kind = by_topic[conn.topic]
            if kind == "drive":
                v = [m.pitch, m.rotation, m.motor_left, m.motor_right]
            elif kind == "cmd":
                v = [m.linear.x, m.angular.z]
            else:
                p, q = m.pose.position, m.pose.orientation
                v = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            out[kind][0].append(ts / 1e9)
            out[kind][1].append(v)
    arr = {k: (np.asarray(t, float), np.asarray(v, float)) for k, (t, v) in out.items()}
    return RawRun(drive=arr["drive"], cmd=arr["cmd"], opti=arr["opti"])
