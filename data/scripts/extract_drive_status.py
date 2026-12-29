#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
extract_drive_status.py

Extrai os dados publicados no tópico /rb23/drive_status de uma ROS 2 bag.

O script preserva duas referências temporais:

1. bag_time_sec:
   Tempo relativo ao primeiro timestamp global da ROS bag. Esta referência
   deve ser utilizada para sincronizar os dados dos encoders com outros
   tópicos, como /Robot/pose.

2. time_from_topic_start_sec:
   Tempo relativo à primeira mensagem do tópico /rb23/drive_status.

Os encoders do RB23 fornecem deslocamentos lineares acumulados em metros.
Como o robô pode permanecer ligado durante vários ensaios, o script também
redefine os deslocamentos em relação à primeira amostra de cada bag:

    motor_left_relative_m  = motor_left_m  - motor_left_m[0]
    motor_right_relative_m = motor_right_m - motor_right_m[0]

Saídas:
-------
1. CSV contendo:
   - bag_timestamp_ns
   - bag_time_sec
   - time_from_topic_start_sec
   - time_sec
   - motor_left_m
   - motor_right_m
   - motor_left_relative_m
   - motor_right_relative_m
   - encoder_difference_m
   - encoder_mean_m
   - pitch
   - rotation

2. Figura diagnóstica contendo:
   - deslocamentos relativos das rodas;
   - diferença acumulada entre as rodas;
   - sinais pitch e rotation.

3. Resumo no terminal contendo:
   - quantidade de mensagens;
   - duração;
   - frequência média;
   - offsets iniciais dos encoders;
   - intervalos dos sinais.

Uso:
----
python3 scripts/extract_drive_status.py \
    --bag rosbags/trial01_straight \
    --output-prefix trial01_straight
"""

import argparse
import csv
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


TOPIC_NAME = "/rb23/drive_status"


def parse_arguments() -> argparse.Namespace:
    """Lê os argumentos fornecidos pela linha de comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Extrai os dados de /rb23/drive_status de uma ROS 2 bag."
        )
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
        help="Pasta utilizada para salvar o arquivo CSV."
    )

    parser.add_argument(
        "--figure-dir",
        default="figures",
        help="Pasta utilizada para salvar a figura diagnóstica."
    )

    return parser.parse_args()


def read_drive_status(
    bag_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Lê o tópico /rb23/drive_status da ROS 2 bag.

    Retorna:
    - timestamps originais da bag, em nanossegundos;
    - tempo relativo ao início global da bag;
    - tempo relativo à primeira mensagem do tópico;
    - deslocamento acumulado da roda esquerda;
    - deslocamento acumulado da roda direita;
    - pitch;
    - rotation.
    """

    storage_options = rosbag2_py.StorageOptions(
        uri=str(bag_path),
        storage_id="sqlite3",
    )

    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = rosbag2_py.SequentialReader()
    reader.open(
        storage_options,
        converter_options,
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
    motor_left_m: List[float] = []
    motor_right_m: List[float] = []
    pitch_values: List[float] = []
    rotation_values: List[float] = []

    while reader.has_next():
        topic_name, serialized_data, timestamp_ns = (
            reader.read_next()
        )

        # A primeira mensagem lida define o início temporal global
        # da ROS bag, independentemente do tópico.
        if bag_start_timestamp_ns is None:
            bag_start_timestamp_ns = timestamp_ns

        if topic_name != TOPIC_NAME:
            continue

        message = deserialize_message(
            serialized_data,
            message_type,
        )

        timestamps_ns.append(timestamp_ns)
        motor_left_m.append(float(message.motor_left))
        motor_right_m.append(float(message.motor_right))
        pitch_values.append(float(message.pitch))
        rotation_values.append(float(message.rotation))

    if not timestamps_ns:
        raise RuntimeError(
            f"Nenhuma mensagem válida foi encontrada em {TOPIC_NAME}."
        )

    if bag_start_timestamp_ns is None:
        raise RuntimeError(
            "Não foi possível identificar o timestamp inicial da bag."
        )

    timestamps_ns_array = np.asarray(
        timestamps_ns,
        dtype=np.int64,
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
        np.asarray(motor_left_m, dtype=np.float64),
        np.asarray(motor_right_m, dtype=np.float64),
        np.asarray(pitch_values, dtype=np.float64),
        np.asarray(rotation_values, dtype=np.float64),
    )


def calculate_relative_encoder_values(
    motor_left_m: np.ndarray,
    motor_right_m: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Calcula os deslocamentos relativos ao início de cada bag.

    Retorna:
    - deslocamento relativo da roda esquerda;
    - deslocamento relativo da roda direita;
    - diferença acumulada entre as rodas;
    - deslocamento médio acumulado do centro do robô.
    """

    motor_left_relative_m = (
        motor_left_m - motor_left_m[0]
    )

    motor_right_relative_m = (
        motor_right_m - motor_right_m[0]
    )

    encoder_difference_m = (
        motor_right_relative_m
        - motor_left_relative_m
    )

    encoder_mean_m = 0.5 * (
        motor_left_relative_m
        + motor_right_relative_m
    )

    return (
        motor_left_relative_m,
        motor_right_relative_m,
        encoder_difference_m,
        encoder_mean_m,
    )


def save_csv(
    output_path: Path,
    timestamps_ns: np.ndarray,
    bag_time_sec: np.ndarray,
    time_from_topic_start_sec: np.ndarray,
    motor_left_m: np.ndarray,
    motor_right_m: np.ndarray,
    pitch: np.ndarray,
    rotation: np.ndarray,
) -> None:
    """Salva os dados extraídos e processados em um arquivo CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        motor_left_relative_m,
        motor_right_relative_m,
        encoder_difference_m,
        encoder_mean_m,
    ) = calculate_relative_encoder_values(
        motor_left_m,
        motor_right_m,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "bag_timestamp_ns",
            "bag_time_sec",
            "time_from_topic_start_sec",
            "time_sec",
            "motor_left_m",
            "motor_right_m",
            "motor_left_relative_m",
            "motor_right_relative_m",
            "encoder_difference_m",
            "encoder_mean_m",
            "pitch",
            "rotation",
        ])

        for index in range(len(bag_time_sec)):
            writer.writerow([
                str(int(timestamps_ns[index])),
                f"{bag_time_sec[index]:.9f}",
                f"{time_from_topic_start_sec[index]:.9f}",
                f"{bag_time_sec[index]:.9f}",
                f"{motor_left_m[index]:.9f}",
                f"{motor_right_m[index]:.9f}",
                f"{motor_left_relative_m[index]:.9f}",
                f"{motor_right_relative_m[index]:.9f}",
                f"{encoder_difference_m[index]:.9f}",
                f"{encoder_mean_m[index]:.9f}",
                f"{pitch[index]:.9f}",
                f"{rotation[index]:.9f}",
            ])


def save_figure(
    output_path: Path,
    bag_time_sec: np.ndarray,
    motor_left_m: np.ndarray,
    motor_right_m: np.ndarray,
    pitch: np.ndarray,
    rotation: np.ndarray,
) -> None:
    """Gera a figura diagnóstica dos sinais de deslocamento e orientação."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        motor_left_relative_m,
        motor_right_relative_m,
        encoder_difference_m,
        _,
    ) = calculate_relative_encoder_values(
        motor_left_m,
        motor_right_m,
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 8),
        sharex=True,
    )

    axes[0].plot(
        bag_time_sec,
        motor_left_relative_m,
        label="Left encoder",
    )

    axes[0].plot(
        bag_time_sec,
        motor_right_relative_m,
        label="Right encoder",
    )

    axes[0].set_ylabel(
        "Relative accumulated\n displacement (m)"
    )

    axes[0].set_title(
        "Wheel displacement relative to the first bag sample"
    )

    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(
        bag_time_sec,
        encoder_difference_m,
    )

    axes[1].axhline(
        0.0,
        linewidth=0.8,
    )

    axes[1].set_ylabel(
        r"$s_R-s_L$ (m)"
    )

    axes[1].set_title(
        "Accumulated difference between wheel displacements"
    )

    axes[1].grid(True)

    axes[2].plot(
        bag_time_sec,
        pitch,
        label="Pitch",
    )

    axes[2].plot(
        bag_time_sec,
        rotation,
        label="Rotation",
    )

    axes[2].set_xlabel(
        "Time from bag start (s)"
    )

    axes[2].set_ylabel(
        "Orientation signal (rad)"
    )

    axes[2].set_title(
        "Onboard orientation signals"
    )

    axes[2].grid(True)
    axes[2].legend()

    fig.suptitle(
        "RB23 drive-status signals"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def print_summary(
    bag_time_sec: np.ndarray,
    time_from_topic_start_sec: np.ndarray,
    motor_left_m: np.ndarray,
    motor_right_m: np.ndarray,
    pitch: np.ndarray,
    rotation: np.ndarray,
) -> None:
    """Exibe um resumo numérico dos sinais extraídos."""

    if len(bag_time_sec) > 1:
        intervals_sec = np.diff(bag_time_sec)

        mean_interval_sec = float(
            np.mean(intervals_sec)
        )

        median_interval_sec = float(
            np.median(intervals_sec)
        )

        mean_frequency_hz = (
            1.0 / mean_interval_sec
            if mean_interval_sec > 0.0
            else float("nan")
        )

        median_frequency_hz = (
            1.0 / median_interval_sec
            if median_interval_sec > 0.0
            else float("nan")
        )
    else:
        mean_frequency_hz = float("nan")
        median_frequency_hz = float("nan")

    (
        motor_left_relative_m,
        motor_right_relative_m,
        encoder_difference_m,
        encoder_mean_m,
    ) = calculate_relative_encoder_values(
        motor_left_m,
        motor_right_m,
    )

    print()
    print("===================================================")
    print("Resumo de /rb23/drive_status")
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

    print(
        f"Frequência média: {mean_frequency_hz:.3f} Hz"
    )

    print(
        f"Frequência mediana: {median_frequency_hz:.3f} Hz"
    )

    print()
    print("Offsets absolutos no início da bag:")

    print(
        "  Encoder esquerdo: "
        f"{motor_left_m[0]:.6f} m"
    )

    print(
        "  Encoder direito:  "
        f"{motor_right_m[0]:.6f} m"
    )

    print()
    print("Deslocamentos relativos ao início da bag:")

    print(
        "  Roda esquerda: "
        f"{motor_left_relative_m.min():.3f} a "
        f"{motor_left_relative_m.max():.3f} m"
    )

    print(
        "  Roda direita:  "
        f"{motor_right_relative_m.min():.3f} a "
        f"{motor_right_relative_m.max():.3f} m"
    )

    print(
        "  Média das rodas: "
        f"{encoder_mean_m.min():.3f} a "
        f"{encoder_mean_m.max():.3f} m"
    )

    print(
        "  Diferença s_R-s_L: "
        f"{encoder_difference_m.min():.3f} a "
        f"{encoder_difference_m.max():.3f} m"
    )

    print()
    print("Sinais de orientação:")

    print(
        f"  Pitch: {pitch.min():.3f} a "
        f"{pitch.max():.3f} rad"
    )

    print(
        f"  Rotation: {rotation.min():.3f} a "
        f"{rotation.max():.3f} rad"
    )

    print("===================================================")
    print()


def main() -> None:
    """Função principal."""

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
        / f"{args.output_prefix}_drive_status.csv"
    )

    figure_path = (
        Path(args.figure_dir)
        / f"{args.output_prefix}_drive_status.png"
    )

    (
        timestamps_ns,
        bag_time_sec,
        time_from_topic_start_sec,
        motor_left_m,
        motor_right_m,
        pitch,
        rotation,
    ) = read_drive_status(bag_path)

    save_csv(
        csv_path,
        timestamps_ns,
        bag_time_sec,
        time_from_topic_start_sec,
        motor_left_m,
        motor_right_m,
        pitch,
        rotation,
    )

    save_figure(
        figure_path,
        bag_time_sec,
        motor_left_m,
        motor_right_m,
        pitch,
        rotation,
    )

    print_summary(
        bag_time_sec,
        time_from_topic_start_sec,
        motor_left_m,
        motor_right_m,
        pitch,
        rotation,
    )

    print(
        f"CSV salvo em: {csv_path.resolve()}"
    )

    print(
        f"Figura salva em: {figure_path.resolve()}"
    )


if __name__ == "__main__":
    main()