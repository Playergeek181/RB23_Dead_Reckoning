#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
extract_robot_pose.py

Extrai a pose do RB23 fornecida pelo OptiTrack no tópico /Robot/pose.

A origem temporal utilizada é o primeiro timestamp global da ROS bag.
Isso permite sincronização rigorosa com outros tópicos, como
/rb23/drive_status.

Saídas:
-------
CSV contendo:
- timestamp original da bag;
- tempo relativo ao início global da bag;
- tempo relativo ao início do tópico;
- posição;
- posição relativa à primeira pose;
- quaternion;
- roll, pitch e yaw;
- ângulos unwrapped.

Figura diagnóstica contendo:
- trajetórias nos planos XY, XZ e YZ;
- posição ao longo do tempo;
- ângulos de Euler;
- ângulos de Euler sem descontinuidades.
"""

import argparse
import csv
import math
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


TOPIC_NAME = "/Robot/pose"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrai a pose OptiTrack publicada em /Robot/pose."
    )

    parser.add_argument(
        "--bag",
        required=True,
        help="Caminho para a pasta da ROS 2 bag."
    )

    parser.add_argument(
        "--output-prefix",
        required=True,
        help="Prefixo utilizado nos arquivos de saída."
    )

    parser.add_argument(
        "--csv-dir",
        default="processed_data",
        help="Pasta para salvar o CSV."
    )

    parser.add_argument(
        "--figure-dir",
        default="figures",
        help="Pasta para salvar a figura."
    )

    return parser.parse_args()


def normalize_quaternion(
    qx: float,
    qy: float,
    qz: float,
    qw: float,
) -> tuple[float, float, float, float]:

    norm = math.sqrt(
        qx * qx
        + qy * qy
        + qz * qz
        + qw * qw
    )

    if norm <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0

    return (
        qx / norm,
        qy / norm,
        qz / norm,
        qw / norm,
    )


def quaternion_to_euler(
    qx: float,
    qy: float,
    qz: float,
    qw: float,
) -> tuple[float, float, float]:

    qx, qy, qz, qw = normalize_quaternion(
        qx,
        qy,
        qz,
        qw,
    )

    sin_roll_cos_pitch = 2.0 * (
        qw * qx + qy * qz
    )

    cos_roll_cos_pitch = 1.0 - 2.0 * (
        qx * qx + qy * qy
    )

    roll = math.atan2(
        sin_roll_cos_pitch,
        cos_roll_cos_pitch,
    )

    sin_pitch = 2.0 * (
        qw * qy - qz * qx
    )

    sin_pitch = max(
        -1.0,
        min(1.0, sin_pitch)
    )

    pitch = math.asin(sin_pitch)

    sin_yaw_cos_pitch = 2.0 * (
        qw * qz + qx * qy
    )

    cos_yaw_cos_pitch = 1.0 - 2.0 * (
        qy * qy + qz * qz
    )

    yaw = math.atan2(
        sin_yaw_cos_pitch,
        cos_yaw_cos_pitch,
    )

    return roll, pitch, yaw


def read_robot_pose(
    bag_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Lê /Robot/pose preservando o timestamp global da bag.
    """

    storage_options = rosbag2_py.StorageOptions(
        uri=str(bag_path),
        storage_id="sqlite3"
    )

    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr"
    )

    reader = rosbag2_py.SequentialReader()
    reader.open(
        storage_options,
        converter_options
    )

    topic_types = {
        metadata.name: metadata.type
        for metadata in reader.get_all_topics_and_types()
    }

    if TOPIC_NAME not in topic_types:
        available_topics = "\n".join(
            sorted(topic_types.keys())
        )

        raise RuntimeError(
            f"O tópico {TOPIC_NAME} não foi encontrado na bag.\n"
            f"Tópicos disponíveis:\n{available_topics}"
        )

    message_type = get_message(
        topic_types[TOPIC_NAME]
    )

    bag_start_timestamp_ns = None

    timestamps_ns: List[int] = []

    position_x: List[float] = []
    position_y: List[float] = []
    position_z: List[float] = []

    quaternion_x: List[float] = []
    quaternion_y: List[float] = []
    quaternion_z: List[float] = []
    quaternion_w: List[float] = []

    roll_values: List[float] = []
    pitch_values: List[float] = []
    yaw_values: List[float] = []

    while reader.has_next():
        topic_name, serialized_data, timestamp_ns = reader.read_next()

        if bag_start_timestamp_ns is None:
            bag_start_timestamp_ns = timestamp_ns

        if topic_name != TOPIC_NAME:
            continue

        msg = deserialize_message(
            serialized_data,
            message_type
        )

        x = float(msg.pose.position.x)
        y = float(msg.pose.position.y)
        z = float(msg.pose.position.z)

        qx = float(msg.pose.orientation.x)
        qy = float(msg.pose.orientation.y)
        qz = float(msg.pose.orientation.z)
        qw = float(msg.pose.orientation.w)

        roll, pitch, yaw = quaternion_to_euler(
            qx,
            qy,
            qz,
            qw,
        )

        timestamps_ns.append(timestamp_ns)

        position_x.append(x)
        position_y.append(y)
        position_z.append(z)

        quaternion_x.append(qx)
        quaternion_y.append(qy)
        quaternion_z.append(qz)
        quaternion_w.append(qw)

        roll_values.append(roll)
        pitch_values.append(pitch)
        yaw_values.append(yaw)

    if not timestamps_ns:
        raise RuntimeError(
            f"Nenhuma mensagem válida foi encontrada em {TOPIC_NAME}."
        )

    if bag_start_timestamp_ns is None:
        raise RuntimeError(
            "Não foi possível identificar o início da bag."
        )

    timestamps_ns_array = np.asarray(
        timestamps_ns,
        dtype=np.int64
    )

    bag_time_sec = (
        timestamps_ns_array - bag_start_timestamp_ns
    ).astype(np.float64) * 1e-9

    time_from_topic_start_sec = (
        timestamps_ns_array - timestamps_ns_array[0]
    ).astype(np.float64) * 1e-9

    return (
        timestamps_ns_array,
        bag_time_sec,
        time_from_topic_start_sec,
        np.asarray(position_x, dtype=np.float64),
        np.asarray(position_y, dtype=np.float64),
        np.asarray(position_z, dtype=np.float64),
        np.asarray(quaternion_x, dtype=np.float64),
        np.asarray(quaternion_y, dtype=np.float64),
        np.asarray(quaternion_z, dtype=np.float64),
        np.asarray(quaternion_w, dtype=np.float64),
        np.asarray(roll_values, dtype=np.float64),
        np.asarray(pitch_values, dtype=np.float64),
        np.asarray(yaw_values, dtype=np.float64),
    )


def save_csv(
    output_path: Path,
    timestamps_ns: np.ndarray,
    bag_time_sec: np.ndarray,
    time_from_topic_start_sec: np.ndarray,
    position_x: np.ndarray,
    position_y: np.ndarray,
    position_z: np.ndarray,
    quaternion_x: np.ndarray,
    quaternion_y: np.ndarray,
    quaternion_z: np.ndarray,
    quaternion_w: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    yaw: np.ndarray,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    relative_x = position_x - position_x[0]
    relative_y = position_y - position_y[0]
    relative_z = position_z - position_z[0]

    roll_unwrapped = np.unwrap(roll)
    pitch_unwrapped = np.unwrap(pitch)
    yaw_unwrapped = np.unwrap(yaw)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "bag_timestamp_ns",
            "bag_time_sec",
            "time_from_topic_start_sec",
            "time_sec",
            "position_x_m",
            "position_y_m",
            "position_z_m",
            "relative_x_m",
            "relative_y_m",
            "relative_z_m",
            "quaternion_x",
            "quaternion_y",
            "quaternion_z",
            "quaternion_w",
            "roll_rad",
            "pitch_rad",
            "yaw_rad",
            "roll_unwrapped_rad",
            "pitch_unwrapped_rad",
            "yaw_unwrapped_rad",
        ])

        for index in range(len(bag_time_sec)):
            writer.writerow([
                str(int(timestamps_ns[index])),
                f"{bag_time_sec[index]:.9f}",
                f"{time_from_topic_start_sec[index]:.9f}",
                f"{bag_time_sec[index]:.9f}",
                f"{position_x[index]:.9f}",
                f"{position_y[index]:.9f}",
                f"{position_z[index]:.9f}",
                f"{relative_x[index]:.9f}",
                f"{relative_y[index]:.9f}",
                f"{relative_z[index]:.9f}",
                f"{quaternion_x[index]:.9f}",
                f"{quaternion_y[index]:.9f}",
                f"{quaternion_z[index]:.9f}",
                f"{quaternion_w[index]:.9f}",
                f"{roll[index]:.9f}",
                f"{pitch[index]:.9f}",
                f"{yaw[index]:.9f}",
                f"{roll_unwrapped[index]:.9f}",
                f"{pitch_unwrapped[index]:.9f}",
                f"{yaw_unwrapped[index]:.9f}",
            ])


def save_figure(
    output_path: Path,
    bag_time_sec: np.ndarray,
    position_x: np.ndarray,
    position_y: np.ndarray,
    position_z: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    yaw: np.ndarray,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    relative_x = position_x - position_x[0]
    relative_y = position_y - position_y[0]
    relative_z = position_z - position_z[0]

    roll_unwrapped = np.unwrap(roll)
    pitch_unwrapped = np.unwrap(pitch)
    yaw_unwrapped = np.unwrap(yaw)

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(12, 12)
    )

    axes[0, 0].plot(relative_x, relative_y)
    axes[0, 0].scatter(
        relative_x[0],
        relative_y[0],
        marker="o",
        label="Start"
    )
    axes[0, 0].scatter(
        relative_x[-1],
        relative_y[-1],
        marker="x",
        label="End"
    )
    axes[0, 0].set_xlabel("Relative X (m)")
    axes[0, 0].set_ylabel("Relative Y (m)")
    axes[0, 0].set_title("Trajectory in XY plane")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[1, 0].plot(relative_x, relative_z)
    axes[1, 0].set_xlabel("Relative X (m)")
    axes[1, 0].set_ylabel("Relative Z (m)")
    axes[1, 0].set_title("Trajectory in XZ plane")
    axes[1, 0].axis("equal")
    axes[1, 0].grid(True)

    axes[2, 0].plot(relative_y, relative_z)
    axes[2, 0].set_xlabel("Relative Y (m)")
    axes[2, 0].set_ylabel("Relative Z (m)")
    axes[2, 0].set_title("Trajectory in YZ plane")
    axes[2, 0].axis("equal")
    axes[2, 0].grid(True)

    axes[0, 1].plot(
        bag_time_sec,
        relative_x,
        label="X"
    )
    axes[0, 1].plot(
        bag_time_sec,
        relative_y,
        label="Y"
    )
    axes[0, 1].plot(
        bag_time_sec,
        relative_z,
        label="Z"
    )
    axes[0, 1].set_xlabel("Time from bag start (s)")
    axes[0, 1].set_ylabel("Relative position (m)")
    axes[0, 1].set_title("Position components")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 1].plot(
        bag_time_sec,
        roll,
        label="Roll"
    )
    axes[1, 1].plot(
        bag_time_sec,
        pitch,
        label="Pitch"
    )
    axes[1, 1].plot(
        bag_time_sec,
        yaw,
        label="Yaw"
    )
    axes[1, 1].set_xlabel("Time from bag start (s)")
    axes[1, 1].set_ylabel("Angle (rad)")
    axes[1, 1].set_title("Euler angles")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    axes[2, 1].plot(
        bag_time_sec,
        roll_unwrapped,
        label="Roll unwrapped"
    )
    axes[2, 1].plot(
        bag_time_sec,
        pitch_unwrapped,
        label="Pitch unwrapped"
    )
    axes[2, 1].plot(
        bag_time_sec,
        yaw_unwrapped,
        label="Yaw unwrapped"
    )
    axes[2, 1].set_xlabel("Time from bag start (s)")
    axes[2, 1].set_ylabel("Angle (rad)")
    axes[2, 1].set_title("Unwrapped Euler angles")
    axes[2, 1].grid(True)
    axes[2, 1].legend()

    fig.suptitle(
        "RB23 OptiTrack pose diagnostics"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def print_summary(
    bag_time_sec: np.ndarray,
    time_from_topic_start_sec: np.ndarray,
    position_x: np.ndarray,
    position_y: np.ndarray,
    position_z: np.ndarray,
    roll: np.ndarray,
    pitch: np.ndarray,
    yaw: np.ndarray,
) -> None:

    if len(bag_time_sec) > 1:
        intervals = np.diff(bag_time_sec)
        mean_interval = float(np.mean(intervals))

        frequency_hz = (
            1.0 / mean_interval
            if mean_interval > 0.0
            else float("nan")
        )
    else:
        frequency_hz = float("nan")

    relative_x = position_x - position_x[0]
    relative_y = position_y - position_y[0]
    relative_z = position_z - position_z[0]

    print()
    print("===================================================")
    print("Resumo de /Robot/pose")
    print("===================================================")
    print(f"Mensagens: {len(bag_time_sec)}")
    print(
        "Primeira mensagem em relação ao início da bag: "
        f"{bag_time_sec[0]:.6f} s"
    )
    print(
        "Última mensagem em relação ao início da bag: "
        f"{bag_time_sec[-1]:.6f} s"
    )
    print(
        "Duração interna do tópico: "
        f"{time_from_topic_start_sec[-1]:.3f} s"
    )
    print(f"Frequência média: {frequency_hz:.3f} Hz")
    print()

    print("Amplitude relativa observada:")
    print(
        f"  X: amplitude={np.ptp(relative_x):.4f} m"
    )
    print(
        f"  Y: amplitude={np.ptp(relative_y):.4f} m"
    )
    print(
        f"  Z: amplitude={np.ptp(relative_z):.4f} m"
    )
    print()

    print("Orientação inicial:")
    print(
        f"  roll={roll[0]:.6f} rad | "
        f"pitch={pitch[0]:.6f} rad | "
        f"yaw={yaw[0]:.6f} rad"
    )

    print("Orientação final:")
    print(
        f"  roll={roll[-1]:.6f} rad | "
        f"pitch={pitch[-1]:.6f} rad | "
        f"yaw={yaw[-1]:.6f} rad"
    )

    print("===================================================")
    print()


def main() -> None:
    args = parse_arguments()

    bag_path = Path(
        args.bag
    ).expanduser().resolve()

    if not bag_path.exists():
        raise FileNotFoundError(
            f"A ROS bag não foi encontrada: {bag_path}"
        )

    csv_path = (
        Path(args.csv_dir)
        / f"{args.output_prefix}_robot_pose.csv"
    )

    figure_path = (
        Path(args.figure_dir)
        / f"{args.output_prefix}_robot_pose.png"
    )

    (
        timestamps_ns,
        bag_time_sec,
        time_from_topic_start_sec,
        position_x,
        position_y,
        position_z,
        quaternion_x,
        quaternion_y,
        quaternion_z,
        quaternion_w,
        roll,
        pitch,
        yaw,
    ) = read_robot_pose(bag_path)

    save_csv(
        csv_path,
        timestamps_ns,
        bag_time_sec,
        time_from_topic_start_sec,
        position_x,
        position_y,
        position_z,
        quaternion_x,
        quaternion_y,
        quaternion_z,
        quaternion_w,
        roll,
        pitch,
        yaw,
    )

    save_figure(
        figure_path,
        bag_time_sec,
        position_x,
        position_y,
        position_z,
        roll,
        pitch,
        yaw,
    )

    print_summary(
        bag_time_sec,
        time_from_topic_start_sec,
        position_x,
        position_y,
        position_z,
        roll,
        pitch,
        yaw,
    )

    print(f"CSV salvo em: {csv_path.resolve()}")
    print(f"Figura salva em: {figure_path.resolve()}")


if __name__ == "__main__":
    main()