#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compare_trajectories.py

Compara a trajetória do RB23 reconstruída por dead reckoning com a
trajetória de referência fornecida pelo sistema OptiTrack.

Esta versão utiliza a base temporal global da ROS bag. Portanto, não
detecta nem redefine independentemente o início do movimento em cada
fonte.

Entradas:
---------
1. CSV gerado por reconstruct_dead_reckoning.py:
   - time_sec
   - x_dead_reckoning_m
   - y_dead_reckoning_m
   - theta_dead_reckoning_rad

   Observação:
   Na versão atual do pipeline, time_sec já corresponde ao tempo global
   da bag, pois foi herdado do CSV produzido por extract_drive_status.py.

2. CSV gerado por extract_robot_pose.py:
   - bag_time_sec
   - position_x_m
   - position_y_m
   - yaw_unwrapped_rad

Operações:
----------
1. Determina o intervalo temporal comum entre as duas fontes.
2. Seleciona as amostras de dead reckoning presentes nesse intervalo.
3. Interpola o OptiTrack nos mesmos instantes do dead reckoning.
4. Translada ambas as trajetórias para a posição inicial comum.
5. Rotaciona o OptiTrack para o frame longitudinal inicial do robô.
6. Normaliza as orientações para zero no instante inicial.
7. Calcula erros ponto a ponto de posição e orientação.
8. Gera CSV e figura diagnóstica.

Uso:
----
python3 scripts/compare_trajectories.py \
    --dead-reckoning processed_data/trial01_straight_dead_reckoning.csv \
    --optitrack processed_data/trial01_straight_robot_pose.csv \
    --output-prefix trial01_straight_synced \
    --gt-heading-offset 3.141592653589793
"""

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def parse_arguments() -> argparse.Namespace:
    """Lê os argumentos fornecidos pela linha de comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Compara o dead reckoning com o OptiTrack utilizando "
            "a base temporal global da ROS bag."
        )
    )

    parser.add_argument(
        "--dead-reckoning",
        required=True,
        help="CSV produzido por reconstruct_dead_reckoning.py."
    )

    parser.add_argument(
        "--optitrack",
        required=True,
        help="CSV produzido por extract_robot_pose.py."
    )

    parser.add_argument(
        "--output-prefix",
        required=True,
        help="Prefixo utilizado nos arquivos de saída."
    )

    parser.add_argument(
        "--gt-heading-offset",
        type=float,
        default=0.0,
        help=(
            "Offset angular constante, em radianos, entre o eixo "
            "longitudinal definido no rigid body do OptiTrack e a "
            "direção frontal física do robô. Valor padrão: 0 rad."
        )
    )

    parser.add_argument(
        "--initial-orientation-window",
        type=float,
        default=0.50,
        help=(
            "Janela inicial utilizada para estimar o yaw inicial médio "
            "do OptiTrack. Valor padrão: 0.50 s."
        )
    )

    parser.add_argument(
        "--csv-dir",
        default="processed_data",
        help="Pasta utilizada para salvar o CSV."
    )

    parser.add_argument(
        "--figure-dir",
        default="figures",
        help="Pasta utilizada para salvar a figura."
    )

    return parser.parse_args()


def read_csv(
    input_path: Path
) -> tuple[List[str], List[dict]]:
    """Lê um arquivo CSV e retorna cabeçalho e linhas."""

    with input_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise RuntimeError(
                f"O arquivo não possui cabeçalho: {input_path}"
            )

        rows = list(reader)

    if not rows:
        raise RuntimeError(
            f"Nenhuma amostra foi encontrada em: {input_path}"
        )

    return list(reader.fieldnames), rows


def numeric_column(
    rows: List[dict],
    column_name: str,
    input_path: Path,
) -> np.ndarray:
    """Converte uma coluna do CSV para vetor NumPy."""

    values = []

    for line_number, row in enumerate(rows, start=2):
        try:
            values.append(float(row[column_name]))

        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Valor inválido na coluna '{column_name}', "
                f"linha {line_number}, arquivo {input_path}."
            ) from exc

    return np.asarray(values, dtype=np.float64)


def read_dead_reckoning_csv(
    input_path: Path
) -> Dict[str, np.ndarray]:
    """Lê os dados de dead reckoning."""

    fieldnames, rows = read_csv(input_path)

    required_columns = {
        "x_dead_reckoning_m",
        "y_dead_reckoning_m",
        "theta_dead_reckoning_rad",
    }

    missing = required_columns - set(fieldnames)

    if missing:
        raise RuntimeError(
            f"Colunas ausentes em {input_path}: {sorted(missing)}"
        )

    # O CSV atual de dead reckoning possui time_sec, que já representa
    # o tempo global da bag. A lógica também aceita bag_time_sec caso
    # essa coluna seja adicionada futuramente.
    if "bag_time_sec" in fieldnames:
        time_column = "bag_time_sec"
    elif "time_sec" in fieldnames:
        time_column = "time_sec"
    else:
        raise RuntimeError(
            "O CSV de dead reckoning não possui bag_time_sec nem time_sec."
        )

    return {
        "time_sec": numeric_column(
            rows,
            time_column,
            input_path
        ),
        "x_m": numeric_column(
            rows,
            "x_dead_reckoning_m",
            input_path
        ),
        "y_m": numeric_column(
            rows,
            "y_dead_reckoning_m",
            input_path
        ),
        "theta_rad": numeric_column(
            rows,
            "theta_dead_reckoning_rad",
            input_path
        ),
    }


def read_optitrack_csv(
    input_path: Path
) -> Dict[str, np.ndarray]:
    """Lê os dados de referência do OptiTrack."""

    fieldnames, rows = read_csv(input_path)

    required_columns = {
        "bag_time_sec",
        "position_x_m",
        "position_y_m",
        "yaw_unwrapped_rad",
    }

    missing = required_columns - set(fieldnames)

    if missing:
        raise RuntimeError(
            f"Colunas ausentes em {input_path}: {sorted(missing)}"
        )

    return {
        "time_sec": numeric_column(
            rows,
            "bag_time_sec",
            input_path
        ),
        "x_m": numeric_column(
            rows,
            "position_x_m",
            input_path
        ),
        "y_m": numeric_column(
            rows,
            "position_y_m",
            input_path
        ),
        "yaw_rad": numeric_column(
            rows,
            "yaw_unwrapped_rad",
            input_path
        ),
    }


def validate_time_vector(
    time_sec: np.ndarray,
    source_name: str,
) -> None:
    """Verifica se o vetor de tempo é válido e crescente."""

    if len(time_sec) < 2:
        raise RuntimeError(
            f"{source_name}: número insuficiente de amostras."
        )

    if not np.all(np.isfinite(time_sec)):
        raise RuntimeError(
            f"{source_name}: o vetor de tempo contém valores inválidos."
        )

    if np.any(np.diff(time_sec) <= 0.0):
        raise RuntimeError(
            f"{source_name}: o vetor de tempo não é estritamente crescente."
        )


def rotate_points(
    x_m: np.ndarray,
    y_m: np.ndarray,
    angle_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotaciona pontos bidimensionais em torno da origem."""

    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)

    rotated_x = (
        cosine * x_m
        - sine * y_m
    )

    rotated_y = (
        sine * x_m
        + cosine * y_m
    )

    return rotated_x, rotated_y


def circular_mean(
    angles_rad: np.ndarray
) -> float:
    """Calcula a média circular de ângulos."""

    if len(angles_rad) == 0:
        raise RuntimeError(
            "Não há amostras para calcular a média circular."
        )

    mean_sine = float(
        np.mean(np.sin(angles_rad))
    )

    mean_cosine = float(
        np.mean(np.cos(angles_rad))
    )

    return math.atan2(
        mean_sine,
        mean_cosine
    )


def wrap_to_pi(
    angle_rad: np.ndarray
) -> np.ndarray:
    """Normaliza ângulos para o intervalo [-pi, pi)."""

    return (
        angle_rad + np.pi
    ) % (
        2.0 * np.pi
    ) - np.pi


def compare_trajectories(
    dead_reckoning: Dict[str, np.ndarray],
    optitrack: Dict[str, np.ndarray],
    gt_heading_offset_rad: float,
    initial_orientation_window_sec: float,
) -> Dict[str, np.ndarray | float]:
    """
    Sincroniza temporalmente, alinha espacialmente e compara as trajetórias.
    """

    dr_time = dead_reckoning["time_sec"]
    dr_x = dead_reckoning["x_m"]
    dr_y = dead_reckoning["y_m"]
    dr_theta = dead_reckoning["theta_rad"]

    gt_time = optitrack["time_sec"]
    gt_x = optitrack["x_m"]
    gt_y = optitrack["y_m"]
    gt_yaw = np.unwrap(optitrack["yaw_rad"])

    validate_time_vector(
        dr_time,
        "Dead reckoning"
    )

    validate_time_vector(
        gt_time,
        "OptiTrack"
    )

    common_start_time = max(
        dr_time[0],
        gt_time[0]
    )

    common_end_time = min(
        dr_time[-1],
        gt_time[-1]
    )

    if common_end_time <= common_start_time:
        raise RuntimeError(
            "Não existe intervalo temporal comum entre as fontes."
        )

    # Usa os instantes do dead reckoning como grade de comparação.
    common_mask = (
        (dr_time >= common_start_time)
        & (dr_time <= common_end_time)
    )

    comparison_absolute_time = dr_time[common_mask]

    if len(comparison_absolute_time) < 2:
        raise RuntimeError(
            "O intervalo comum possui poucas amostras."
        )

    comparison_time = (
        comparison_absolute_time
        - common_start_time
    )

    dr_x_common = dr_x[common_mask]
    dr_y_common = dr_y[common_mask]
    dr_theta_common = dr_theta[common_mask]

    # Interpola o OptiTrack nos timestamps exatos dos encoders.
    gt_x_interpolated = np.interp(
        comparison_absolute_time,
        gt_time,
        gt_x
    )

    gt_y_interpolated = np.interp(
        comparison_absolute_time,
        gt_time,
        gt_y
    )

    gt_yaw_interpolated = np.interp(
        comparison_absolute_time,
        gt_time,
        gt_yaw
    )

    # ------------------------------------------------------------------
    # Alinhamento do dead reckoning
    # ------------------------------------------------------------------

    dr_x_relative = (
        dr_x_common - dr_x_common[0]
    )

    dr_y_relative = (
        dr_y_common - dr_y_common[0]
    )

    dr_initial_theta = float(
        dr_theta_common[0]
    )

    dr_x_aligned, dr_y_aligned = rotate_points(
        dr_x_relative,
        dr_y_relative,
        -dr_initial_theta
    )

    dr_theta_aligned = (
        dr_theta_common - dr_initial_theta
    )

    # ------------------------------------------------------------------
    # Alinhamento do OptiTrack
    # ------------------------------------------------------------------

    gt_x_relative = (
        gt_x_interpolated
        - gt_x_interpolated[0]
    )

    gt_y_relative = (
        gt_y_interpolated
        - gt_y_interpolated[0]
    )

    initial_window_mask = (
        comparison_time
        <= initial_orientation_window_sec
    )

    if np.count_nonzero(initial_window_mask) == 0:
        initial_window_mask = np.zeros_like(
            comparison_time,
            dtype=bool
        )
        initial_window_mask[0] = True

    gt_initial_yaw = circular_mean(
        gt_yaw_interpolated[
            initial_window_mask
        ]
    )

    # O offset é utilizado somente para definir a direção longitudinal
    # física da trajetória no plano.
    gt_initial_longitudinal_heading = (
        gt_initial_yaw
        + gt_heading_offset_rad
    )

    gt_x_aligned, gt_y_aligned = rotate_points(
        gt_x_relative,
        gt_y_relative,
        -gt_initial_longitudinal_heading
    )

    # A orientação relativa do corpo não deve receber o offset constante,
    # pois ele cancelaria entre o instante atual e o inicial.
    gt_theta_aligned = np.unwrap(
        gt_yaw_interpolated
        - gt_initial_yaw
    )

    # ------------------------------------------------------------------
    # Erros ponto a ponto
    # ------------------------------------------------------------------

    error_x_m = (
        dr_x_aligned - gt_x_aligned
    )

    error_y_m = (
        dr_y_aligned - gt_y_aligned
    )

    position_error_m = np.hypot(
        error_x_m,
        error_y_m
    )

    heading_error_rad = wrap_to_pi(
        dr_theta_aligned
        - gt_theta_aligned
    )

    return {
        "bag_time_sec": comparison_absolute_time,
        "time_sec": comparison_time,

        "dead_reckoning_x_m": dr_x_aligned,
        "dead_reckoning_y_m": dr_y_aligned,
        "dead_reckoning_theta_rad": dr_theta_aligned,

        "optitrack_x_m": gt_x_aligned,
        "optitrack_y_m": gt_y_aligned,
        "optitrack_theta_rad": gt_theta_aligned,

        "error_x_m": error_x_m,
        "error_y_m": error_y_m,
        "position_error_m": position_error_m,
        "heading_error_rad": heading_error_rad,

        "common_start_time_sec": common_start_time,
        "common_end_time_sec": common_end_time,
        "gt_initial_yaw_rad": gt_initial_yaw,
        "gt_heading_offset_rad": gt_heading_offset_rad,
        "gt_initial_longitudinal_heading_rad": (
            gt_initial_longitudinal_heading
        ),
    }


def save_csv(
    output_path: Path,
    data: Dict[str, np.ndarray | float],
) -> None:
    """Salva os sinais alinhados e os erros ponto a ponto."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "bag_time_sec",
        "time_sec",
        "dead_reckoning_x_m",
        "dead_reckoning_y_m",
        "dead_reckoning_theta_rad",
        "optitrack_x_m",
        "optitrack_y_m",
        "optitrack_theta_rad",
        "error_x_m",
        "error_y_m",
        "position_error_m",
        "heading_error_rad",
    ]

    sample_count = len(data["time_sec"])

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)
        writer.writerow(fieldnames)

        for index in range(sample_count):
            writer.writerow([
                f"{float(data[field][index]):.9f}"
                for field in fieldnames
            ])


def save_figure(
    output_path: Path,
    data: Dict[str, np.ndarray | float],
) -> None:
    """Gera a figura diagnóstica de comparação."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    time_sec = data["time_sec"]

    dr_x = data["dead_reckoning_x_m"]
    dr_y = data["dead_reckoning_y_m"]
    dr_theta = data[
        "dead_reckoning_theta_rad"
    ]

    gt_x = data["optitrack_x_m"]
    gt_y = data["optitrack_y_m"]
    gt_theta = data["optitrack_theta_rad"]

    position_error = data["position_error_m"]
    heading_error = data["heading_error_rad"]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9)
    )

    axes[0, 0].plot(
        gt_x,
        gt_y,
        label="OptiTrack"
    )

    axes[0, 0].plot(
        dr_x,
        dr_y,
        label="Dead reckoning"
    )

    axes[0, 0].scatter(
        0.0,
        0.0,
        marker="o",
        label="Start"
    )

    axes[0, 0].set_xlabel("X (m)")
    axes[0, 0].set_ylabel("Y (m)")
    axes[0, 0].set_title("Time-synchronized trajectories")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(
        time_sec,
        gt_x,
        label="OptiTrack X"
    )

    axes[0, 1].plot(
        time_sec,
        dr_x,
        label="Dead reckoning X"
    )

    axes[0, 1].plot(
        time_sec,
        gt_y,
        label="OptiTrack Y"
    )

    axes[0, 1].plot(
        time_sec,
        dr_y,
        label="Dead reckoning Y"
    )

    axes[0, 1].set_xlabel("Time in common interval (s)")
    axes[0, 1].set_ylabel("Position (m)")
    axes[0, 1].set_title("Position components")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 0].plot(
        time_sec,
        gt_theta,
        label="OptiTrack yaw"
    )

    axes[1, 0].plot(
        time_sec,
        dr_theta,
        label="Dead-reckoning theta"
    )

    axes[1, 0].set_xlabel("Time in common interval (s)")
    axes[1, 0].set_ylabel("Orientation (rad)")
    axes[1, 0].set_title("Relative orientation")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(
        time_sec,
        position_error,
        label="Position error (m)"
    )

    axes[1, 1].plot(
        time_sec,
        heading_error,
        label="Heading error (rad)"
    )

    axes[1, 1].set_xlabel("Time in common interval (s)")
    axes[1, 1].set_ylabel("Pointwise error")
    axes[1, 1].set_title("Pointwise comparison errors")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    fig.suptitle(
        "RB23 synchronized OptiTrack and dead-reckoning comparison"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def print_summary(
    data: Dict[str, np.ndarray | float],
) -> None:
    """Exibe um resumo do alinhamento temporal e espacial."""

    print()
    print("===================================================")
    print("Resumo da comparação sincronizada")
    print("===================================================")

    print(
        "Início do intervalo comum na bag: "
        f"{data['common_start_time_sec']:.6f} s"
    )

    print(
        "Fim do intervalo comum na bag: "
        f"{data['common_end_time_sec']:.6f} s"
    )

    print(
        "Duração do intervalo comum: "
        f"{data['common_end_time_sec'] - data['common_start_time_sec']:.6f} s"
    )

    print(
        f"Amostras comparadas: {len(data['time_sec'])}"
    )

    print()

    print(
        "Yaw inicial médio do OptiTrack: "
        f"{data['gt_initial_yaw_rad']:.6f} rad"
    )

    print(
        "Offset longitudinal aplicado: "
        f"{data['gt_heading_offset_rad']:.6f} rad"
    )

    print(
        "Direção longitudinal inicial utilizada: "
        f"{data['gt_initial_longitudinal_heading_rad']:.6f} rad"
    )

    print()

    print("Pose final no frame alinhado:")

    print(
        "  Dead reckoning: "
        f"x={data['dead_reckoning_x_m'][-1]:.6f} m | "
        f"y={data['dead_reckoning_y_m'][-1]:.6f} m | "
        f"theta={data['dead_reckoning_theta_rad'][-1]:.6f} rad"
    )

    print(
        "  OptiTrack:      "
        f"x={data['optitrack_x_m'][-1]:.6f} m | "
        f"y={data['optitrack_y_m'][-1]:.6f} m | "
        f"theta={data['optitrack_theta_rad'][-1]:.6f} rad"
    )

    print("===================================================")
    print()


def main() -> None:
    """Função principal."""

    args = parse_arguments()

    dead_reckoning_path = Path(
        args.dead_reckoning
    ).expanduser().resolve()

    optitrack_path = Path(
        args.optitrack
    ).expanduser().resolve()

    if not dead_reckoning_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {dead_reckoning_path}"
        )

    if not optitrack_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {optitrack_path}"
        )

    dead_reckoning = read_dead_reckoning_csv(
        dead_reckoning_path
    )

    optitrack = read_optitrack_csv(
        optitrack_path
    )

    comparison = compare_trajectories(
        dead_reckoning=dead_reckoning,
        optitrack=optitrack,
        gt_heading_offset_rad=args.gt_heading_offset,
        initial_orientation_window_sec=(
            args.initial_orientation_window
        ),
    )

    csv_path = (
        Path(args.csv_dir)
        / f"{args.output_prefix}_comparison.csv"
    )

    figure_path = (
        Path(args.figure_dir)
        / f"{args.output_prefix}_comparison.png"
    )

    save_csv(
        csv_path,
        comparison
    )

    save_figure(
        figure_path,
        comparison
    )

    print_summary(
        comparison
    )

    print(f"CSV salvo em: {csv_path.resolve()}")
    print(f"Figura salva em: {figure_path.resolve()}")


if __name__ == "__main__":
    main()