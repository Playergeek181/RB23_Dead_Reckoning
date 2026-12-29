#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
reconstruct_dead_reckoning.py

Reconstrói a trajetória do RB23 por dead reckoning a partir dos
deslocamentos lineares acumulados das rodas esquerda e direita.

Entrada
-------
Arquivo CSV produzido por extract_drive_status.py.

O script utiliza preferencialmente as colunas:

    motor_left_relative_m
    motor_right_relative_m

Essas colunas representam os deslocamentos das rodas referenciados à
primeira amostra de cada bag.

Para manter compatibilidade com versões anteriores do pipeline, caso as
colunas relativas não existam, o script utiliza:

    motor_left_m
    motor_right_m

e realiza internamente a subtração da primeira amostra.

Modelo cinemático
-----------------
Para cada amostra k:

    delta_s_left(k) =
        s_left(k) - s_left(k-1)

    delta_s_right(k) =
        s_right(k) - s_right(k-1)

    delta_s(k) =
        [delta_s_right(k) + delta_s_left(k)] / 2

    delta_theta(k) =
        angular_sign *
        [delta_s_right(k) - delta_s_left(k)] / wheel_base

    theta_mid(k) =
        theta(k-1) + delta_theta(k)/2

    x(k) =
        x(k-1) + delta_s(k) * cos(theta_mid(k))

    y(k) =
        y(k-1) + delta_s(k) * sin(theta_mid(k))

    theta(k) =
        theta(k-1) + delta_theta(k)

Saídas
------
1. Arquivo CSV contendo:

   - bag_timestamp_ns
   - bag_time_sec
   - time_from_topic_start_sec
   - time_sec
   - delta_time_sec
   - motor_left_relative_m
   - motor_right_relative_m
   - delta_s_left_m
   - delta_s_right_m
   - delta_s_center_m
   - delta_theta_rad
   - midpoint_theta_rad
   - x_dead_reckoning_m
   - y_dead_reckoning_m
   - theta_dead_reckoning_rad
   - cumulative_path_length_m

2. Figura diagnóstica contendo:

   - trajetória reconstruída no plano XY;
   - componentes x e y ao longo do tempo;
   - orientação theta;
   - incrementos das rodas e do centro.

3. Resumo no terminal.

Uso
---
python3 scripts/reconstruct_dead_reckoning.py \
    --input processed_data/trial01_straight_drive_status.csv \
    --output-prefix trial01_straight \
    --wheel-base 0.08
"""

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_WHEEL_BASE_M = 0.08


def parse_arguments() -> argparse.Namespace:
    """Lê os argumentos fornecidos pela linha de comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Reconstrói a trajetória do RB23 por dead reckoning "
            "a partir dos deslocamentos das rodas."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="CSV produzido por extract_drive_status.py."
    )

    parser.add_argument(
        "--output-prefix",
        required=True,
        help="Prefixo utilizado nos arquivos de saída."
    )

    parser.add_argument(
        "--wheel-base",
        type=float,
        default=DEFAULT_WHEEL_BASE_M,
        help=(
            "Distância efetiva entre as rodas, em metros. "
            f"Valor padrão: {DEFAULT_WHEEL_BASE_M:.3f} m."
        )
    )

    parser.add_argument(
        "--angular-sign",
        type=float,
        choices=(-1.0, 1.0),
        default=1.0,
        help=(
            "Convenção de sinal da variação angular. "
            "Use 1 para delta_theta=(delta_s_right-delta_s_left)/b "
            "e -1 para inverter o sinal."
        )
    )

    parser.add_argument(
        "--initial-x",
        type=float,
        default=0.0,
        help="Posição inicial x, em metros."
    )

    parser.add_argument(
        "--initial-y",
        type=float,
        default=0.0,
        help="Posição inicial y, em metros."
    )

    parser.add_argument(
        "--initial-theta",
        type=float,
        default=0.0,
        help="Orientação inicial, em radianos."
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


def read_csv_rows(
    input_path: Path,
) -> tuple[List[str], List[dict]]:
    """Lê o CSV e retorna o cabeçalho e as linhas."""

    with input_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise RuntimeError(
                f"O CSV não possui cabeçalho: {input_path}"
            )

        rows = list(reader)

    if not rows:
        raise RuntimeError(
            f"Nenhuma amostra foi encontrada em: {input_path}"
        )

    return list(reader.fieldnames), rows


def read_float_column(
    rows: List[dict],
    column_name: str,
    input_path: Path,
) -> np.ndarray:
    """Converte uma coluna numérica do CSV para NumPy."""

    values: List[float] = []

    for line_number, row in enumerate(rows, start=2):
        try:
            values.append(
                float(row[column_name])
            )

        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Valor inválido na coluna '{column_name}', "
                f"linha {line_number}, arquivo {input_path}."
            ) from exc

    return np.asarray(
        values,
        dtype=np.float64,
    )


def read_int_column(
    rows: List[dict],
    column_name: str,
    input_path: Path,
) -> np.ndarray:
    """Converte uma coluna inteira do CSV para NumPy."""

    values: List[int] = []

    for line_number, row in enumerate(rows, start=2):
        try:
            values.append(
                int(row[column_name])
            )

        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Valor inválido na coluna '{column_name}', "
                f"linha {line_number}, arquivo {input_path}."
            ) from exc

    return np.asarray(
        values,
        dtype=np.int64,
    )


def read_drive_status_csv(
    input_path: Path,
) -> Dict[str, np.ndarray]:
    """
    Lê o CSV produzido por extract_drive_status.py.

    Usa preferencialmente os encoders relativos. Se eles não existirem,
    calcula internamente os valores relativos a partir dos encoders
    absolutos.
    """

    fieldnames, rows = read_csv_rows(
        input_path
    )

    available_columns = set(
        fieldnames
    )

    if "bag_time_sec" in available_columns:
        bag_time_sec = read_float_column(
            rows,
            "bag_time_sec",
            input_path,
        )

    elif "time_sec" in available_columns:
        bag_time_sec = read_float_column(
            rows,
            "time_sec",
            input_path,
        )

    else:
        raise RuntimeError(
            "O CSV não possui bag_time_sec nem time_sec."
        )

    if "time_from_topic_start_sec" in available_columns:
        time_from_topic_start_sec = read_float_column(
            rows,
            "time_from_topic_start_sec",
            input_path,
        )

    else:
        time_from_topic_start_sec = (
            bag_time_sec - bag_time_sec[0]
        )

    if "bag_timestamp_ns" in available_columns:
        bag_timestamp_ns = read_int_column(
            rows,
            "bag_timestamp_ns",
            input_path,
        )

    else:
        bag_timestamp_ns = np.rint(
            bag_time_sec * 1e9
        ).astype(np.int64)

    if (
        "motor_left_relative_m" in available_columns
        and "motor_right_relative_m" in available_columns
    ):
        motor_left_relative_m = read_float_column(
            rows,
            "motor_left_relative_m",
            input_path,
        )

        motor_right_relative_m = read_float_column(
            rows,
            "motor_right_relative_m",
            input_path,
        )

        relative_source = "relative_columns"

    elif (
        "motor_left_m" in available_columns
        and "motor_right_m" in available_columns
    ):
        motor_left_absolute_m = read_float_column(
            rows,
            "motor_left_m",
            input_path,
        )

        motor_right_absolute_m = read_float_column(
            rows,
            "motor_right_m",
            input_path,
        )

        motor_left_relative_m = (
            motor_left_absolute_m
            - motor_left_absolute_m[0]
        )

        motor_right_relative_m = (
            motor_right_absolute_m
            - motor_right_absolute_m[0]
        )

        relative_source = "calculated_from_absolute"

    else:
        raise RuntimeError(
            "O CSV não possui colunas de encoder relativas nem absolutas."
        )

    return {
        "bag_timestamp_ns": bag_timestamp_ns,
        "bag_time_sec": bag_time_sec,
        "time_from_topic_start_sec": (
            time_from_topic_start_sec
        ),
        "motor_left_relative_m": (
            motor_left_relative_m
        ),
        "motor_right_relative_m": (
            motor_right_relative_m
        ),
        "relative_source": np.asarray(
            [relative_source],
            dtype=object,
        ),
    }


def validate_input_data(
    data: Dict[str, np.ndarray],
    wheel_base_m: float,
) -> None:
    """Valida a consistência dos dados de entrada."""

    bag_time_sec = data[
        "bag_time_sec"
    ]

    motor_left_relative_m = data[
        "motor_left_relative_m"
    ]

    motor_right_relative_m = data[
        "motor_right_relative_m"
    ]

    sample_count = len(
        bag_time_sec
    )

    if sample_count < 2:
        raise RuntimeError(
            "São necessárias pelo menos duas amostras."
        )

    if not (
        len(motor_left_relative_m) == sample_count
        and len(motor_right_relative_m) == sample_count
    ):
        raise RuntimeError(
            "Os vetores possuem tamanhos incompatíveis."
        )

    if not np.all(
        np.isfinite(bag_time_sec)
    ):
        raise RuntimeError(
            "O vetor de tempo contém valores inválidos."
        )

    if not np.all(
        np.isfinite(motor_left_relative_m)
    ):
        raise RuntimeError(
            "O encoder esquerdo contém valores inválidos."
        )

    if not np.all(
        np.isfinite(motor_right_relative_m)
    ):
        raise RuntimeError(
            "O encoder direito contém valores inválidos."
        )

    if np.any(
        np.diff(bag_time_sec) <= 0.0
    ):
        raise RuntimeError(
            "O vetor de tempo não é estritamente crescente."
        )

    if wheel_base_m <= 0.0:
        raise ValueError(
            "A distância entre as rodas deve ser maior que zero."
        )


def reconstruct_dead_reckoning(
    input_data: Dict[str, np.ndarray],
    wheel_base_m: float,
    angular_sign: float,
    initial_x_m: float,
    initial_y_m: float,
    initial_theta_rad: float,
) -> Dict[str, np.ndarray]:
    """
    Reconstrói a pose do robô pelo modelo diferencial discreto.
    """

    bag_timestamp_ns = input_data[
        "bag_timestamp_ns"
    ]

    bag_time_sec = input_data[
        "bag_time_sec"
    ]

    time_from_topic_start_sec = input_data[
        "time_from_topic_start_sec"
    ]

    motor_left_relative_m = input_data[
        "motor_left_relative_m"
    ]

    motor_right_relative_m = input_data[
        "motor_right_relative_m"
    ]

    sample_count = len(
        bag_time_sec
    )

    delta_time_sec = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    delta_s_left_m = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    delta_s_right_m = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    delta_s_center_m = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    delta_theta_rad = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    midpoint_theta_rad = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    x_dead_reckoning_m = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    y_dead_reckoning_m = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    theta_dead_reckoning_rad = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    cumulative_path_length_m = np.zeros(
        sample_count,
        dtype=np.float64,
    )

    x_dead_reckoning_m[0] = (
        initial_x_m
    )

    y_dead_reckoning_m[0] = (
        initial_y_m
    )

    theta_dead_reckoning_rad[0] = (
        initial_theta_rad
    )

    midpoint_theta_rad[0] = (
        initial_theta_rad
    )

    for k in range(
        1,
        sample_count,
    ):
        delta_time_sec[k] = (
            bag_time_sec[k]
            - bag_time_sec[k - 1]
        )

        delta_s_left_m[k] = (
            motor_left_relative_m[k]
            - motor_left_relative_m[k - 1]
        )

        delta_s_right_m[k] = (
            motor_right_relative_m[k]
            - motor_right_relative_m[k - 1]
        )

        delta_s_center_m[k] = 0.5 * (
            delta_s_right_m[k]
            + delta_s_left_m[k]
        )

        delta_theta_rad[k] = (
            angular_sign
            * (
                delta_s_right_m[k]
                - delta_s_left_m[k]
            )
            / wheel_base_m
        )

        midpoint_theta_rad[k] = (
            theta_dead_reckoning_rad[k - 1]
            + 0.5 * delta_theta_rad[k]
        )

        x_dead_reckoning_m[k] = (
            x_dead_reckoning_m[k - 1]
            + delta_s_center_m[k]
            * math.cos(
                midpoint_theta_rad[k]
            )
        )

        y_dead_reckoning_m[k] = (
            y_dead_reckoning_m[k - 1]
            + delta_s_center_m[k]
            * math.sin(
                midpoint_theta_rad[k]
            )
        )

        theta_dead_reckoning_rad[k] = (
            theta_dead_reckoning_rad[k - 1]
            + delta_theta_rad[k]
        )

        cumulative_path_length_m[k] = (
            cumulative_path_length_m[k - 1]
            + abs(
                delta_s_center_m[k]
            )
        )

    return {
        "bag_timestamp_ns": bag_timestamp_ns,
        "bag_time_sec": bag_time_sec,
        "time_from_topic_start_sec": (
            time_from_topic_start_sec
        ),
        "time_sec": bag_time_sec,
        "delta_time_sec": delta_time_sec,
        "motor_left_relative_m": (
            motor_left_relative_m
        ),
        "motor_right_relative_m": (
            motor_right_relative_m
        ),
        "delta_s_left_m": delta_s_left_m,
        "delta_s_right_m": delta_s_right_m,
        "delta_s_center_m": delta_s_center_m,
        "delta_theta_rad": delta_theta_rad,
        "midpoint_theta_rad": (
            midpoint_theta_rad
        ),
        "x_dead_reckoning_m": (
            x_dead_reckoning_m
        ),
        "y_dead_reckoning_m": (
            y_dead_reckoning_m
        ),
        "theta_dead_reckoning_rad": (
            theta_dead_reckoning_rad
        ),
        "cumulative_path_length_m": (
            cumulative_path_length_m
        ),
    }


def save_csv(
    output_path: Path,
    data: Dict[str, np.ndarray],
) -> None:
    """Salva os resultados da reconstrução em CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "bag_timestamp_ns",
        "bag_time_sec",
        "time_from_topic_start_sec",
        "time_sec",
        "delta_time_sec",
        "motor_left_relative_m",
        "motor_right_relative_m",
        "delta_s_left_m",
        "delta_s_right_m",
        "delta_s_center_m",
        "delta_theta_rad",
        "midpoint_theta_rad",
        "x_dead_reckoning_m",
        "y_dead_reckoning_m",
        "theta_dead_reckoning_rad",
        "cumulative_path_length_m",
    ]

    sample_count = len(
        data["bag_time_sec"]
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.writer(
            csv_file
        )

        writer.writerow(
            fieldnames
        )

        for index in range(
            sample_count
        ):
            row = []

            for field in fieldnames:
                value = data[field][index]

                if field == "bag_timestamp_ns":
                    row.append(
                        str(int(value))
                    )
                else:
                    row.append(
                        f"{float(value):.9f}"
                    )

            writer.writerow(
                row
            )


def save_figure(
    output_path: Path,
    data: Dict[str, np.ndarray],
) -> None:
    """Gera a figura diagnóstica da trajetória reconstruída."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    bag_time_sec = data[
        "bag_time_sec"
    ]

    x_m = data[
        "x_dead_reckoning_m"
    ]

    y_m = data[
        "y_dead_reckoning_m"
    ]

    theta_rad = data[
        "theta_dead_reckoning_rad"
    ]

    delta_s_left_m = data[
        "delta_s_left_m"
    ]

    delta_s_right_m = data[
        "delta_s_right_m"
    ]

    delta_s_center_m = data[
        "delta_s_center_m"
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
    )

    axes[0, 0].plot(
        x_m,
        y_m,
        label="Dead reckoning",
    )

    axes[0, 0].scatter(
        x_m[0],
        y_m[0],
        marker="o",
        label="Start",
    )

    axes[0, 0].scatter(
        x_m[-1],
        y_m[-1],
        marker="x",
        label="End",
    )

    axes[0, 0].set_xlabel(
        "X dead reckoning (m)"
    )

    axes[0, 0].set_ylabel(
        "Y dead reckoning (m)"
    )

    axes[0, 0].set_title(
        "Reconstructed trajectory"
    )

    axes[0, 0].axis(
        "equal"
    )

    axes[0, 0].grid(
        True
    )

    axes[0, 0].legend()

    axes[0, 1].plot(
        bag_time_sec,
        x_m,
        label="X",
    )

    axes[0, 1].plot(
        bag_time_sec,
        y_m,
        label="Y",
    )

    axes[0, 1].set_xlabel(
        "Time from bag start (s)"
    )

    axes[0, 1].set_ylabel(
        "Position (m)"
    )

    axes[0, 1].set_title(
        "Dead-reckoning position components"
    )

    axes[0, 1].grid(
        True
    )

    axes[0, 1].legend()

    axes[1, 0].plot(
        bag_time_sec,
        theta_rad,
    )

    axes[1, 0].set_xlabel(
        "Time from bag start (s)"
    )

    axes[1, 0].set_ylabel(
        r"$\theta_{DR}$ (rad)"
    )

    axes[1, 0].set_title(
        "Dead-reckoning orientation"
    )

    axes[1, 0].grid(
        True
    )

    axes[1, 1].plot(
        bag_time_sec,
        delta_s_left_m,
        label=r"$\Delta s_L$",
    )

    axes[1, 1].plot(
        bag_time_sec,
        delta_s_right_m,
        label=r"$\Delta s_R$",
    )

    axes[1, 1].plot(
        bag_time_sec,
        delta_s_center_m,
        label=r"$\Delta s$",
    )

    axes[1, 1].set_xlabel(
        "Time from bag start (s)"
    )

    axes[1, 1].set_ylabel(
        "Incremental displacement (m)"
    )

    axes[1, 1].set_title(
        "Wheel and center increments"
    )

    axes[1, 1].grid(
        True
    )

    axes[1, 1].legend()

    fig.suptitle(
        "RB23 dead-reckoning reconstruction"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def print_summary(
    data: Dict[str, np.ndarray],
    wheel_base_m: float,
    angular_sign: float,
    relative_source: str,
) -> None:
    """Apresenta uma síntese da reconstrução."""

    bag_time_sec = data[
        "bag_time_sec"
    ]

    x_m = data[
        "x_dead_reckoning_m"
    ]

    y_m = data[
        "y_dead_reckoning_m"
    ]

    theta_rad = data[
        "theta_dead_reckoning_rad"
    ]

    delta_s_left_m = data[
        "delta_s_left_m"
    ]

    delta_s_right_m = data[
        "delta_s_right_m"
    ]

    delta_s_center_m = data[
        "delta_s_center_m"
    ]

    delta_theta_rad = data[
        "delta_theta_rad"
    ]

    cumulative_path_length_m = data[
        "cumulative_path_length_m"
    ]

    net_displacement_m = math.hypot(
        x_m[-1] - x_m[0],
        y_m[-1] - y_m[0],
    )

    print()
    print("===================================================")
    print("Resumo da reconstrução por dead reckoning")
    print("===================================================")

    print(
        f"Amostras: {len(bag_time_sec)}"
    )

    print(
        "Primeira amostra na bag: "
        f"{bag_time_sec[0]:.6f} s"
    )

    print(
        "Última amostra na bag: "
        f"{bag_time_sec[-1]:.6f} s"
    )

    print(
        "Duração: "
        f"{bag_time_sec[-1] - bag_time_sec[0]:.3f} s"
    )

    print(
        "Fonte dos encoders relativos: "
        f"{relative_source}"
    )

    print(
        "Distância entre rodas: "
        f"{wheel_base_m:.6f} m"
    )

    print(
        "Convenção angular: "
        f"{angular_sign:+.0f}"
    )

    print()
    print("Condição inicial:")

    print(
        "  Encoder esquerdo relativo: "
        f"{data['motor_left_relative_m'][0]:.6f} m"
    )

    print(
        "  Encoder direito relativo:  "
        f"{data['motor_right_relative_m'][0]:.6f} m"
    )

    print(
        "  Pose: "
        f"x={x_m[0]:.6f} m | "
        f"y={y_m[0]:.6f} m | "
        f"theta={theta_rad[0]:.6f} rad"
    )

    print()
    print("Incrementos:")

    print(
        f"  Delta s_L: "
        f"{delta_s_left_m.min():.4f} a "
        f"{delta_s_left_m.max():.4f} m"
    )

    print(
        f"  Delta s_R: "
        f"{delta_s_right_m.min():.4f} a "
        f"{delta_s_right_m.max():.4f} m"
    )

    print(
        f"  Delta s: "
        f"{delta_s_center_m.min():.4f} a "
        f"{delta_s_center_m.max():.4f} m"
    )

    print(
        f"  Delta theta: "
        f"{delta_theta_rad.min():.4f} a "
        f"{delta_theta_rad.max():.4f} rad"
    )

    print()
    print("Pose final:")

    print(
        f"  x={x_m[-1]:.6f} m | "
        f"y={y_m[-1]:.6f} m | "
        f"theta={theta_rad[-1]:.6f} rad"
    )

    print()

    print(
        "Distância acumulada estimada: "
        f"{cumulative_path_length_m[-1]:.6f} m"
    )

    print(
        "Deslocamento líquido entre início e fim: "
        f"{net_displacement_m:.6f} m"
    )

    print("===================================================")
    print()


def main() -> None:
    """Função principal."""

    args = parse_arguments()

    input_path = Path(
        args.input
    ).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(
            f"O CSV de entrada não foi encontrado: {input_path}"
        )

    input_data = read_drive_status_csv(
        input_path
    )

    validate_input_data(
        input_data,
        args.wheel_base,
    )

    dead_reckoning_data = reconstruct_dead_reckoning(
        input_data=input_data,
        wheel_base_m=args.wheel_base,
        angular_sign=args.angular_sign,
        initial_x_m=args.initial_x,
        initial_y_m=args.initial_y,
        initial_theta_rad=args.initial_theta,
    )

    csv_path = (
        Path(args.csv_dir)
        / f"{args.output_prefix}_dead_reckoning.csv"
    )

    figure_path = (
        Path(args.figure_dir)
        / f"{args.output_prefix}_dead_reckoning.png"
    )

    save_csv(
        csv_path,
        dead_reckoning_data,
    )

    save_figure(
        figure_path,
        dead_reckoning_data,
    )

    relative_source = str(
        input_data["relative_source"][0]
    )

    print_summary(
        dead_reckoning_data,
        args.wheel_base,
        args.angular_sign,
        relative_source,
    )

    print(
        f"CSV salvo em: {csv_path.resolve()}"
    )

    print(
        f"Figura salva em: {figure_path.resolve()}"
    )


if __name__ == "__main__":
    main()