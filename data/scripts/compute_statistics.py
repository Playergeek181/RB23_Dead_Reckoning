#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compute_statistics.py

Calcula métricas quantitativas para todos os experimentos de dead reckoning
do RB23.

O script localiza automaticamente os arquivos:

    processed_data/*_comparison.csv
    processed_data/*_dead_reckoning.csv

Cada arquivo de comparação é associado ao arquivo de dead reckoning que
possui o mesmo prefixo de ensaio.

Saídas
------
1. statistics/master_statistics.csv

   Contém uma linha para cada ensaio e um conjunto amplo de métricas,
   incluindo:

   - identificação do ensaio;
   - tipo de trajetória;
   - repetição;
   - duração;
   - número de amostras;
   - distância acumulada;
   - deslocamento líquido;
   - erros de posição;
   - erros de orientação;
   - métricas normalizadas pela distância e duração.

2. statistics/summary_statistics.csv

   Contém estatísticas agregadas por tipo de trajetória:

   - quantidade de ensaios;
   - média;
   - desvio padrão amostral;
   - mínimo;
   - máximo.

Observação
----------
O script não exclui automaticamente nenhum ensaio. Todos os arquivos
encontrados são incluídos na tabela mestre. A decisão de exclusão ou
tratamento separado deve ser feita posteriormente, após a análise dos dados.

Uso
---
python3 scripts/compute_statistics.py \
    --processed-dir processed_data \
    --output-dir statistics
"""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


COMPARISON_SUFFIX = "_comparison.csv"
DEAD_RECKONING_SUFFIX = "_dead_reckoning.csv"


def parse_arguments() -> argparse.Namespace:
    """Lê os argumentos fornecidos pela linha de comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Calcula métricas estatísticas para todos os ensaios "
            "de dead reckoning do RB23."
        )
    )

    parser.add_argument(
        "--processed-dir",
        default="processed_data",
        help=(
            "Diretório contendo os arquivos CSV processados. "
            "Valor padrão: processed_data."
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="statistics",
        help=(
            "Diretório utilizado para salvar as tabelas. "
            "Valor padrão: statistics."
        ),
    )

    return parser.parse_args()


def read_numeric_csv(
    csv_path: Path,
    required_columns: List[str],
) -> Dict[str, np.ndarray]:
    """
    Lê colunas numéricas específicas de um arquivo CSV.
    """

    values = {
        column: []
        for column in required_columns
    }

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise RuntimeError(
                f"O arquivo não possui cabeçalho: {csv_path}"
            )

        missing_columns = (
            set(required_columns)
            - set(reader.fieldnames)
        )

        if missing_columns:
            raise RuntimeError(
                f"Colunas ausentes em {csv_path}: "
                f"{sorted(missing_columns)}"
            )

        for line_number, row in enumerate(
            reader,
            start=2,
        ):
            try:
                for column in required_columns:
                    values[column].append(
                        float(row[column])
                    )

            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Valor inválido na linha {line_number} "
                    f"do arquivo {csv_path}."
                ) from exc

    if not values[required_columns[0]]:
        raise RuntimeError(
            f"Nenhuma amostra encontrada em {csv_path}."
        )

    return {
        column: np.asarray(
            column_values,
            dtype=np.float64,
        )
        for column, column_values in values.items()
    }


def parse_experiment_name(
    experiment_name: str,
) -> tuple[int, str]:
    """
    Extrai o número da repetição e o tipo de trajetória.

    Exemplos:
        trial01_straight -> 1, straight
        trial05_square   -> 5, square
        trial03_random   -> 3, random
    """

    match = re.fullmatch(
        r"trial(\d+)_(straight|square|random)",
        experiment_name,
    )

    if match is None:
        raise RuntimeError(
            "Nome de ensaio incompatível com o padrão esperado: "
            f"{experiment_name}"
        )

    trial_number = int(
        match.group(1)
    )

    trajectory_type = match.group(2)

    return trial_number, trajectory_type


def safe_ratio(
    numerator: float,
    denominator: float,
) -> float:
    """
    Calcula uma razão evitando divisão por zero.
    """

    if abs(denominator) <= 1e-12:
        return float("nan")

    return numerator / denominator


def sample_standard_deviation(
    values: np.ndarray,
) -> float:
    """
    Calcula o desvio padrão amostral.

    Para uma única amostra, retorna zero.
    """

    if len(values) <= 1:
        return 0.0

    return float(
        np.std(
            values,
            ddof=1,
        )
    )


def compute_trial_statistics(
    experiment_name: str,
    comparison_path: Path,
    dead_reckoning_path: Path,
) -> Dict[str, float | int | str]:
    """
    Calcula as métricas de um único ensaio.
    """

    trial_number, trajectory_type = (
        parse_experiment_name(
            experiment_name
        )
    )

    comparison = read_numeric_csv(
        comparison_path,
        [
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
        ],
    )

    dead_reckoning = read_numeric_csv(
        dead_reckoning_path,
        [
            "bag_time_sec",
            "x_dead_reckoning_m",
            "y_dead_reckoning_m",
            "theta_dead_reckoning_rad",
            "cumulative_path_length_m",
        ],
    )

    time_sec = comparison["time_sec"]

    position_error_m = comparison[
        "position_error_m"
    ]

    heading_error_rad = comparison[
        "heading_error_rad"
    ]

    absolute_heading_error_rad = np.abs(
        heading_error_rad
    )

    error_x_m = comparison["error_x_m"]
    error_y_m = comparison["error_y_m"]

    duration_sec = float(
        time_sec[-1] - time_sec[0]
    )

    sample_count = len(
        time_sec
    )

    mean_sampling_interval_sec = (
        float(np.mean(np.diff(time_sec)))
        if sample_count > 1
        else float("nan")
    )

    mean_sampling_frequency_hz = (
        safe_ratio(
            1.0,
            mean_sampling_interval_sec,
        )
    )

    cumulative_path_length_m = float(
        dead_reckoning[
            "cumulative_path_length_m"
        ][-1]
    )

    dr_x = dead_reckoning[
        "x_dead_reckoning_m"
    ]

    dr_y = dead_reckoning[
        "y_dead_reckoning_m"
    ]

    net_displacement_m = float(
        math.hypot(
            dr_x[-1] - dr_x[0],
            dr_y[-1] - dr_y[0],
        )
    )

    mean_speed_m_s = safe_ratio(
        cumulative_path_length_m,
        duration_sec,
    )

    # ----------------------------------------------------------
    # Métricas de posição
    # ----------------------------------------------------------

    mae_position_m = float(
        np.mean(
            np.abs(position_error_m)
        )
    )

    rmse_position_m = float(
        np.sqrt(
            np.mean(
                position_error_m ** 2
            )
        )
    )

    median_position_error_m = float(
        np.median(position_error_m)
    )

    std_position_error_m = (
        sample_standard_deviation(
            position_error_m
        )
    )

    p90_position_error_m = float(
        np.percentile(
            position_error_m,
            90,
        )
    )

    p95_position_error_m = float(
        np.percentile(
            position_error_m,
            95,
        )
    )

    max_position_error_m = float(
        np.max(position_error_m)
    )

    final_position_error_m = float(
        position_error_m[-1]
    )

    mean_error_x_m = float(
        np.mean(error_x_m)
    )

    mean_error_y_m = float(
        np.mean(error_y_m)
    )

    rmse_error_x_m = float(
        np.sqrt(
            np.mean(
                error_x_m ** 2
            )
        )
    )

    rmse_error_y_m = float(
        np.sqrt(
            np.mean(
                error_y_m ** 2
            )
        )
    )

    final_error_x_m = float(
        error_x_m[-1]
    )

    final_error_y_m = float(
        error_y_m[-1]
    )

    # ----------------------------------------------------------
    # Métricas de orientação
    # ----------------------------------------------------------

    mae_heading_rad = float(
        np.mean(
            absolute_heading_error_rad
        )
    )

    rmse_heading_rad = float(
        np.sqrt(
            np.mean(
                heading_error_rad ** 2
            )
        )
    )

    median_heading_error_rad = float(
        np.median(
            absolute_heading_error_rad
        )
    )

    std_heading_error_rad = (
        sample_standard_deviation(
            absolute_heading_error_rad
        )
    )

    p95_heading_error_rad = float(
        np.percentile(
            absolute_heading_error_rad,
            95,
        )
    )

    max_heading_error_rad = float(
        np.max(
            absolute_heading_error_rad
        )
    )

    final_heading_error_rad = float(
        heading_error_rad[-1]
    )

    final_absolute_heading_error_rad = abs(
        final_heading_error_rad
    )

    # ----------------------------------------------------------
    # Métricas em graus
    # ----------------------------------------------------------

    mae_heading_deg = math.degrees(
        mae_heading_rad
    )

    rmse_heading_deg = math.degrees(
        rmse_heading_rad
    )

    max_heading_error_deg = math.degrees(
        max_heading_error_rad
    )

    final_heading_error_deg = math.degrees(
        final_heading_error_rad
    )

    final_absolute_heading_error_deg = (
        math.degrees(
            final_absolute_heading_error_rad
        )
    )

    # ----------------------------------------------------------
    # Métricas normalizadas
    # ----------------------------------------------------------

    final_position_error_per_meter = (
        safe_ratio(
            final_position_error_m,
            cumulative_path_length_m,
        )
    )

    rmse_position_per_meter = safe_ratio(
        rmse_position_m,
        cumulative_path_length_m,
    )

    mae_position_per_meter = safe_ratio(
        mae_position_m,
        cumulative_path_length_m,
    )

    max_position_error_per_meter = safe_ratio(
        max_position_error_m,
        cumulative_path_length_m,
    )

    final_position_error_percent = (
        100.0
        * final_position_error_per_meter
    )

    rmse_position_percent = (
        100.0
        * rmse_position_per_meter
    )

    final_position_error_per_second = (
        safe_ratio(
            final_position_error_m,
            duration_sec,
        )
    )

    rmse_position_per_second = safe_ratio(
        rmse_position_m,
        duration_sec,
    )

    final_heading_error_per_meter_rad_m = (
        safe_ratio(
            final_absolute_heading_error_rad,
            cumulative_path_length_m,
        )
    )

    rmse_heading_per_meter_rad_m = (
        safe_ratio(
            rmse_heading_rad,
            cumulative_path_length_m,
        )
    )

    return {
        "experiment": experiment_name,
        "trajectory_type": trajectory_type,
        "trial_number": trial_number,
        "analysis_status": "included",
        "notes": "",

        "sample_count": sample_count,
        "duration_sec": duration_sec,
        "mean_sampling_frequency_hz": (
            mean_sampling_frequency_hz
        ),
        "cumulative_path_length_m": (
            cumulative_path_length_m
        ),
        "net_displacement_m": net_displacement_m,
        "mean_speed_m_s": mean_speed_m_s,

        "mae_position_m": mae_position_m,
        "rmse_position_m": rmse_position_m,
        "median_position_error_m": (
            median_position_error_m
        ),
        "std_position_error_m": (
            std_position_error_m
        ),
        "p90_position_error_m": (
            p90_position_error_m
        ),
        "p95_position_error_m": (
            p95_position_error_m
        ),
        "max_position_error_m": (
            max_position_error_m
        ),
        "final_position_error_m": (
            final_position_error_m
        ),

        "mean_error_x_m": mean_error_x_m,
        "mean_error_y_m": mean_error_y_m,
        "rmse_error_x_m": rmse_error_x_m,
        "rmse_error_y_m": rmse_error_y_m,
        "final_error_x_m": final_error_x_m,
        "final_error_y_m": final_error_y_m,

        "mae_heading_rad": mae_heading_rad,
        "rmse_heading_rad": rmse_heading_rad,
        "median_heading_error_rad": (
            median_heading_error_rad
        ),
        "std_heading_error_rad": (
            std_heading_error_rad
        ),
        "p95_heading_error_rad": (
            p95_heading_error_rad
        ),
        "max_heading_error_rad": (
            max_heading_error_rad
        ),
        "final_heading_error_rad": (
            final_heading_error_rad
        ),
        "final_absolute_heading_error_rad": (
            final_absolute_heading_error_rad
        ),

        "mae_heading_deg": mae_heading_deg,
        "rmse_heading_deg": rmse_heading_deg,
        "max_heading_error_deg": (
            max_heading_error_deg
        ),
        "final_heading_error_deg": (
            final_heading_error_deg
        ),
        "final_absolute_heading_error_deg": (
            final_absolute_heading_error_deg
        ),

        "mae_position_per_meter": (
            mae_position_per_meter
        ),
        "rmse_position_per_meter": (
            rmse_position_per_meter
        ),
        "max_position_error_per_meter": (
            max_position_error_per_meter
        ),
        "final_position_error_per_meter": (
            final_position_error_per_meter
        ),
        "rmse_position_percent": (
            rmse_position_percent
        ),
        "final_position_error_percent": (
            final_position_error_percent
        ),
        "rmse_position_per_second": (
            rmse_position_per_second
        ),
        "final_position_error_per_second": (
            final_position_error_per_second
        ),
        "rmse_heading_per_meter_rad_m": (
            rmse_heading_per_meter_rad_m
        ),
        "final_heading_error_per_meter_rad_m": (
            final_heading_error_per_meter_rad_m
        ),
    }


def write_csv(
    output_path: Path,
    rows: List[Dict[str, float | int | str]],
    fieldnames: List[str],
) -> None:
    """Salva uma coleção de linhas em CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            formatted_row = {}

            for field in fieldnames:
                value = row.get(field, "")

                if isinstance(
                    value,
                    (float, np.floating),
                ):
                    if math.isnan(float(value)):
                        formatted_row[field] = ""
                    else:
                        formatted_row[field] = (
                            f"{float(value):.9f}"
                        )

                else:
                    formatted_row[field] = value

            writer.writerow(
                formatted_row
            )


def compute_group_summary(
    master_rows: List[
        Dict[str, float | int | str]
    ],
) -> List[Dict[str, float | int | str]]:
    """
    Calcula estatísticas agregadas por tipo de trajetória.
    """

    grouped_rows = defaultdict(list)

    for row in master_rows:
        grouped_rows[
            str(row["trajectory_type"])
        ].append(row)

    metrics_to_summarize = [
        "duration_sec",
        "cumulative_path_length_m",
        "mean_speed_m_s",
        "mae_position_m",
        "rmse_position_m",
        "max_position_error_m",
        "final_position_error_m",
        "p95_position_error_m",
        "mae_heading_rad",
        "rmse_heading_rad",
        "max_heading_error_rad",
        "final_absolute_heading_error_rad",
        "mae_heading_deg",
        "rmse_heading_deg",
        "max_heading_error_deg",
        "final_absolute_heading_error_deg",
        "mae_position_per_meter",
        "rmse_position_per_meter",
        "final_position_error_per_meter",
        "rmse_position_percent",
        "final_position_error_percent",
    ]

    summary_rows = []

    trajectory_order = {
        "straight": 0,
        "square": 1,
        "random": 2,
    }

    for trajectory_type in sorted(
        grouped_rows.keys(),
        key=lambda value: trajectory_order.get(
            value,
            99,
        ),
    ):
        group = grouped_rows[
            trajectory_type
        ]

        summary_row: Dict[
            str,
            float | int | str
        ] = {
            "trajectory_type": trajectory_type,
            "trial_count": len(group),
        }

        for metric in metrics_to_summarize:
            values = np.asarray(
                [
                    float(row[metric])
                    for row in group
                ],
                dtype=np.float64,
            )

            summary_row[
                f"{metric}_mean"
            ] = float(
                np.mean(values)
            )

            summary_row[
                f"{metric}_std"
            ] = sample_standard_deviation(
                values
            )

            summary_row[
                f"{metric}_min"
            ] = float(
                np.min(values)
            )

            summary_row[
                f"{metric}_max"
            ] = float(
                np.max(values)
            )

        summary_rows.append(
            summary_row
        )

    return summary_rows


def main() -> None:
    """Função principal."""

    args = parse_arguments()

    processed_dir = Path(
        args.processed_dir
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    if not processed_dir.exists():
        raise FileNotFoundError(
            "O diretório de dados processados não foi encontrado: "
            f"{processed_dir}"
        )

    comparison_files = sorted(
        processed_dir.glob(
            f"*{COMPARISON_SUFFIX}"
        )
    )

    if not comparison_files:
        raise RuntimeError(
            "Nenhum arquivo *_comparison.csv foi encontrado em "
            f"{processed_dir}."
        )

    master_rows = []

    successful_count = 0
    failed_count = 0

    print()
    print("=" * 70)
    print("RB23 DEAD-RECKONING STATISTICS")
    print("=" * 70)

    for comparison_path in comparison_files:
        experiment_name = (
            comparison_path.name[
                :-len(COMPARISON_SUFFIX)
            ]
        )

        dead_reckoning_path = (
            processed_dir
            / (
                experiment_name
                + DEAD_RECKONING_SUFFIX
            )
        )

        print(
            f"Processando {experiment_name}...",
            end=" ",
            flush=True,
        )

        if not dead_reckoning_path.exists():
            print(
                "ERRO: arquivo de dead reckoning não encontrado."
            )

            failed_count += 1
            continue

        try:
            row = compute_trial_statistics(
                experiment_name,
                comparison_path,
                dead_reckoning_path,
            )

            master_rows.append(
                row
            )

            successful_count += 1
            print("OK")

        except Exception as exc:
            failed_count += 1
            print(f"ERRO: {exc}")

    if not master_rows:
        raise RuntimeError(
            "Nenhum ensaio foi processado com sucesso."
        )

    trajectory_order = {
        "straight": 0,
        "square": 1,
        "random": 2,
    }

    master_rows.sort(
        key=lambda row: (
            trajectory_order.get(
                str(row["trajectory_type"]),
                99,
            ),
            int(row["trial_number"]),
        )
    )

    master_fieldnames = list(
        master_rows[0].keys()
    )

    master_output_path = (
        output_dir
        / "master_statistics.csv"
    )

    write_csv(
        master_output_path,
        master_rows,
        master_fieldnames,
    )

    summary_rows = compute_group_summary(
        master_rows
    )

    summary_fieldnames = list(
        summary_rows[0].keys()
    )

    summary_output_path = (
        output_dir
        / "summary_statistics.csv"
    )

    write_csv(
        summary_output_path,
        summary_rows,
        summary_fieldnames,
    )

    print()
    print("=" * 70)
    print("PROCESSAMENTO CONCLUÍDO")
    print("=" * 70)

    print(
        f"Ensaios encontrados: {len(comparison_files)}"
    )

    print(
        f"Processados com sucesso: {successful_count}"
    )

    print(
        f"Falhas: {failed_count}"
    )

    print()

    print(
        f"Tabela mestre: {master_output_path}"
    )

    print(
        f"Tabela resumida: {summary_output_path}"
    )

    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
