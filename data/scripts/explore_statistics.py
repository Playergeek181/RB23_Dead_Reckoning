#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
explore_statistics.py

Realiza uma análise exploratória da tabela mestre de métricas dos
experimentos de dead reckoning do RB23.

O script não modifica, exclui ou corrige os dados. Seu objetivo é produzir
relatórios auxiliares para apoiar decisões científicas, como:

- identificar dados ausentes ou métricas constantes;
- verificar redundância entre métricas;
- comparar os tipos de trajetória;
- identificar possíveis valores atípicos;
- verificar quais métricas apresentam maior separação entre os grupos;
- investigar relações entre distância, duração, velocidade e erros.

Entrada
-------
statistics/master_statistics.csv

Saídas
------
statistics/exploration/data_quality_report.csv
statistics/exploration/correlation_matrix.csv
statistics/exploration/high_correlation_pairs.csv
statistics/exploration/group_comparison.csv
statistics/exploration/metric_ranking.csv
statistics/exploration/outlier_report.csv
statistics/exploration/exploratory_report.txt

Observações
-----------
1. A correlação utilizada é a correlação linear de Pearson.
2. O ranking de separação entre grupos utiliza a razão:

       variabilidade entre grupos / variabilidade dentro dos grupos

   Essa razão é descritiva e não constitui, por si só, um teste de hipótese.
3. A detecção de possíveis outliers utiliza o escore robusto baseado na
   mediana e no MAD (Median Absolute Deviation).
4. Nenhum ensaio é excluído automaticamente.

Uso
---
python3 scripts/explore_statistics.py \
    --master statistics/master_statistics.csv \
    --output-dir statistics/exploration
"""

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


IDENTIFIER_COLUMNS = {
    "experiment",
    "trajectory_type",
    "trial_number",
    "analysis_status",
    "notes",
}

DEFAULT_CORE_METRICS = [
    "duration_sec",
    "cumulative_path_length_m",
    "net_displacement_m",
    "mean_speed_m_s",
    "mae_position_m",
    "rmse_position_m",
    "median_position_error_m",
    "std_position_error_m",
    "p95_position_error_m",
    "max_position_error_m",
    "final_position_error_m",
    "mae_heading_deg",
    "rmse_heading_deg",
    "max_heading_error_deg",
    "final_absolute_heading_error_deg",
    "mae_position_per_meter",
    "rmse_position_per_meter",
    "final_position_error_per_meter",
    "rmse_position_percent",
    "final_position_error_percent",
    "rmse_heading_per_meter_rad_m",
    "final_heading_error_per_meter_rad_m",
]

TRAJECTORY_ORDER = {
    "straight": 0,
    "square": 1,
    "random": 2,
}


def parse_arguments() -> argparse.Namespace:
    """Lê os argumentos fornecidos pela linha de comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Realiza a análise exploratória da tabela mestre "
            "dos experimentos do RB23."
        )
    )

    parser.add_argument(
        "--master",
        default="statistics/master_statistics.csv",
        help=(
            "Caminho da tabela mestre. "
            "Valor padrão: statistics/master_statistics.csv."
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="statistics/exploration",
        help=(
            "Diretório para salvar os relatórios exploratórios. "
            "Valor padrão: statistics/exploration."
        ),
    )

    parser.add_argument(
        "--correlation-threshold",
        type=float,
        default=0.90,
        help=(
            "Módulo mínimo da correlação para registrar um par "
            "como altamente correlacionado. Valor padrão: 0.90."
        ),
    )

    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=3.5,
        help=(
            "Limiar do escore robusto para sinalizar possíveis outliers. "
            "Valor padrão: 3.5."
        ),
    )

    return parser.parse_args()


def try_float(value: str) -> Optional[float]:
    """Converte texto para float quando possível."""

    stripped = value.strip()

    if stripped == "":
        return None

    try:
        numeric_value = float(stripped)

    except ValueError:
        return None

    if not math.isfinite(numeric_value):
        return None

    return numeric_value


def read_master_table(
    input_path: Path,
) -> tuple[List[str], List[Dict[str, str]]]:
    """Lê a tabela mestre como uma lista de dicionários."""

    with input_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise RuntimeError(
                f"O arquivo não possui cabeçalho: {input_path}"
            )

        rows = list(reader)
        fieldnames = list(reader.fieldnames)

    if not rows:
        raise RuntimeError(
            f"A tabela mestre não possui linhas: {input_path}"
        )

    required_columns = {
        "experiment",
        "trajectory_type",
        "trial_number",
    }

    missing_columns = (
        required_columns
        - set(fieldnames)
    )

    if missing_columns:
        raise RuntimeError(
            "Colunas de identificação ausentes: "
            f"{sorted(missing_columns)}"
        )

    return fieldnames, rows


def identify_numeric_columns(
    fieldnames: List[str],
    rows: List[Dict[str, str]],
) -> List[str]:
    """
    Identifica colunas que possuem pelo menos um valor numérico e não
    pertencem ao conjunto de identificadores textuais.
    """

    numeric_columns = []

    for column in fieldnames:
        if column in IDENTIFIER_COLUMNS:
            continue

        numeric_count = sum(
            try_float(row.get(column, "")) is not None
            for row in rows
        )

        if numeric_count > 0:
            numeric_columns.append(column)

    return numeric_columns


def numeric_values(
    rows: List[Dict[str, str]],
    column: str,
) -> np.ndarray:
    """Retorna apenas os valores numéricos válidos de uma coluna."""

    values = [
        value
        for row in rows
        if (
            value := try_float(
                row.get(column, "")
            )
        ) is not None
    ]

    return np.asarray(
        values,
        dtype=np.float64,
    )


def paired_numeric_values(
    rows: List[Dict[str, str]],
    column_a: str,
    column_b: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Obtém os pares válidos de duas colunas numéricas."""

    values_a = []
    values_b = []

    for row in rows:
        value_a = try_float(
            row.get(column_a, "")
        )

        value_b = try_float(
            row.get(column_b, "")
        )

        if value_a is None or value_b is None:
            continue

        values_a.append(value_a)
        values_b.append(value_b)

    return (
        np.asarray(values_a, dtype=np.float64),
        np.asarray(values_b, dtype=np.float64),
    )


def sample_std(values: np.ndarray) -> float:
    """Calcula o desvio padrão amostral."""

    if len(values) <= 1:
        return 0.0

    return float(
        np.std(values, ddof=1)
    )


def write_csv(
    output_path: Path,
    rows: List[Dict[str, object]],
    fieldnames: List[str],
) -> None:
    """Salva uma lista de dicionários em CSV."""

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
                    if math.isfinite(float(value)):
                        formatted_row[field] = (
                            f"{float(value):.9f}"
                        )
                    else:
                        formatted_row[field] = ""
                else:
                    formatted_row[field] = value

            writer.writerow(formatted_row)


def compute_data_quality(
    rows: List[Dict[str, str]],
    numeric_columns: List[str],
) -> List[Dict[str, object]]:
    """Produz um diagnóstico de qualidade para cada coluna numérica."""

    report = []
    total_rows = len(rows)

    for column in numeric_columns:
        values = numeric_values(
            rows,
            column,
        )

        valid_count = len(values)
        missing_count = total_rows - valid_count

        if valid_count > 0:
            minimum = float(np.min(values))
            maximum = float(np.max(values))
            mean = float(np.mean(values))
            std = sample_std(values)
            unique_count = len(
                np.unique(values)
            )
            is_constant = unique_count <= 1

        else:
            minimum = float("nan")
            maximum = float("nan")
            mean = float("nan")
            std = float("nan")
            unique_count = 0
            is_constant = True

        report.append({
            "metric": column,
            "row_count": total_rows,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "unique_count": unique_count,
            "is_constant": str(is_constant).lower(),
            "minimum": minimum,
            "maximum": maximum,
            "mean": mean,
            "sample_std": std,
        })

    return report


def pearson_correlation(
    values_a: np.ndarray,
    values_b: np.ndarray,
) -> float:
    """Calcula a correlação linear de Pearson."""

    if len(values_a) < 3:
        return float("nan")

    if np.std(values_a) <= 1e-15:
        return float("nan")

    if np.std(values_b) <= 1e-15:
        return float("nan")

    return float(
        np.corrcoef(
            values_a,
            values_b,
        )[0, 1]
    )


def compute_correlation_outputs(
    rows: List[Dict[str, str]],
    metrics: List[str],
    threshold: float,
) -> tuple[
    List[Dict[str, object]],
    List[Dict[str, object]],
]:
    """
    Calcula a matriz de correlação e lista os pares altamente correlacionados.
    """

    matrix_rows = []
    high_pairs = []

    for metric_a in metrics:
        matrix_row: Dict[str, object] = {
            "metric": metric_a
        }

        for metric_b in metrics:
            values_a, values_b = (
                paired_numeric_values(
                    rows,
                    metric_a,
                    metric_b,
                )
            )

            correlation = pearson_correlation(
                values_a,
                values_b,
            )

            matrix_row[metric_b] = correlation

        matrix_rows.append(matrix_row)

    for index_a, metric_a in enumerate(metrics):
        for index_b in range(
            index_a + 1,
            len(metrics),
        ):
            metric_b = metrics[index_b]

            values_a, values_b = (
                paired_numeric_values(
                    rows,
                    metric_a,
                    metric_b,
                )
            )

            correlation = pearson_correlation(
                values_a,
                values_b,
            )

            if not math.isfinite(correlation):
                continue

            if abs(correlation) >= threshold:
                high_pairs.append({
                    "metric_a": metric_a,
                    "metric_b": metric_b,
                    "pearson_r": correlation,
                    "absolute_r": abs(correlation),
                    "sample_count": len(values_a),
                    "relationship": (
                        "positive"
                        if correlation >= 0.0
                        else "negative"
                    ),
                })

    high_pairs.sort(
        key=lambda row: float(
            row["absolute_r"]
        ),
        reverse=True,
    )

    return matrix_rows, high_pairs


def group_rows_by_trajectory(
    rows: List[Dict[str, str]],
) -> Dict[str, List[Dict[str, str]]]:
    """Agrupa as linhas por tipo de trajetória."""

    groups: Dict[
        str,
        List[Dict[str, str]]
    ] = {}

    for row in rows:
        trajectory_type = row[
            "trajectory_type"
        ]

        groups.setdefault(
            trajectory_type,
            [],
        ).append(row)

    return groups


def compute_group_comparison(
    rows: List[Dict[str, str]],
    metrics: List[str],
) -> List[Dict[str, object]]:
    """
    Calcula estatísticas descritivas de cada métrica por grupo.
    """

    groups = group_rows_by_trajectory(
        rows
    )

    output_rows = []

    for metric in metrics:
        for trajectory_type in sorted(
            groups.keys(),
            key=lambda value: (
                TRAJECTORY_ORDER.get(
                    value,
                    99,
                )
            ),
        ):
            values = numeric_values(
                groups[trajectory_type],
                metric,
            )

            if len(values) == 0:
                continue

            output_rows.append({
                "metric": metric,
                "trajectory_type": trajectory_type,
                "trial_count": len(values),
                "mean": float(np.mean(values)),
                "sample_std": sample_std(values),
                "median": float(np.median(values)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "range": float(
                    np.max(values)
                    - np.min(values)
                ),
            })

    return output_rows


def compute_separation_score(
    rows: List[Dict[str, str]],
    metric: str,
) -> Dict[str, object]:
    """
    Calcula uma razão descritiva entre a variabilidade entre grupos e a
    variabilidade dentro dos grupos.

    Não deve ser interpretada isoladamente como teste estatístico.
    """

    groups = group_rows_by_trajectory(
        rows
    )

    valid_groups = []

    for trajectory_type, group_rows in groups.items():
        values = numeric_values(
            group_rows,
            metric,
        )

        if len(values) > 0:
            valid_groups.append(
                (
                    trajectory_type,
                    values,
                )
            )

    all_values = np.concatenate(
        [
            values
            for _, values in valid_groups
        ]
    )

    overall_mean = float(
        np.mean(all_values)
    )

    between_sum_squares = 0.0
    within_sum_squares = 0.0

    group_means = {}

    for trajectory_type, values in valid_groups:
        group_mean = float(
            np.mean(values)
        )

        group_means[
            trajectory_type
        ] = group_mean

        between_sum_squares += (
            len(values)
            * (
                group_mean
                - overall_mean
            ) ** 2
        )

        within_sum_squares += float(
            np.sum(
                (
                    values
                    - group_mean
                ) ** 2
            )
        )

    separation_ratio = (
        between_sum_squares
        / within_sum_squares
        if within_sum_squares > 1e-15
        else float("inf")
    )

    total_sum_squares = (
        between_sum_squares
        + within_sum_squares
    )

    eta_squared = (
        between_sum_squares
        / total_sum_squares
        if total_sum_squares > 1e-15
        else 0.0
    )

    sorted_group_means = sorted(
        group_means.items(),
        key=lambda item: item[1],
    )

    lowest_group = (
        sorted_group_means[0][0]
        if sorted_group_means
        else ""
    )

    highest_group = (
        sorted_group_means[-1][0]
        if sorted_group_means
        else ""
    )

    return {
        "metric": metric,
        "sample_count": len(all_values),
        "between_sum_squares": (
            between_sum_squares
        ),
        "within_sum_squares": (
            within_sum_squares
        ),
        "separation_ratio": (
            separation_ratio
        ),
        "eta_squared": eta_squared,
        "lowest_mean_group": lowest_group,
        "highest_mean_group": highest_group,
        "straight_mean": group_means.get(
            "straight",
            float("nan"),
        ),
        "square_mean": group_means.get(
            "square",
            float("nan"),
        ),
        "random_mean": group_means.get(
            "random",
            float("nan"),
        ),
    }


def compute_metric_ranking(
    rows: List[Dict[str, str]],
    metrics: List[str],
) -> List[Dict[str, object]]:
    """Ordena as métricas pela separação descritiva entre grupos."""

    ranking = [
        compute_separation_score(
            rows,
            metric,
        )
        for metric in metrics
    ]

    ranking.sort(
        key=lambda row: float(
            row["eta_squared"]
        ),
        reverse=True,
    )

    for rank, row in enumerate(
        ranking,
        start=1,
    ):
        row["rank"] = rank

    field_order = [
        "rank",
        "metric",
        "sample_count",
        "eta_squared",
        "separation_ratio",
        "lowest_mean_group",
        "highest_mean_group",
        "straight_mean",
        "square_mean",
        "random_mean",
        "between_sum_squares",
        "within_sum_squares",
    ]

    return [
        {
            field: row[field]
            for field in field_order
        }
        for row in ranking
    ]


def robust_z_scores(
    values: np.ndarray,
) -> np.ndarray:
    """
    Calcula escores robustos usando mediana e MAD.

    Escore robusto:
        0.6745 * (x - mediana) / MAD
    """

    median = float(
        np.median(values)
    )

    absolute_deviations = np.abs(
        values - median
    )

    mad = float(
        np.median(
            absolute_deviations
        )
    )

    if mad <= 1e-15:
        return np.zeros_like(
            values,
            dtype=np.float64,
        )

    return (
        0.6745
        * (
            values - median
        )
        / mad
    )


def compute_outlier_report(
    rows: List[Dict[str, str]],
    metrics: List[str],
    threshold: float,
) -> List[Dict[str, object]]:
    """
    Sinaliza possíveis outliers dentro de cada tipo de trajetória.
    """

    groups = group_rows_by_trajectory(
        rows
    )

    output_rows = []

    for trajectory_type, group_rows in groups.items():
        if len(group_rows) < 3:
            continue

        for metric in metrics:
            valid_entries = []

            for row in group_rows:
                value = try_float(
                    row.get(metric, "")
                )

                if value is not None:
                    valid_entries.append(
                        (
                            row["experiment"],
                            value,
                        )
                    )

            if len(valid_entries) < 3:
                continue

            values = np.asarray(
                [
                    value
                    for _, value
                    in valid_entries
                ],
                dtype=np.float64,
            )

            robust_scores = robust_z_scores(
                values
            )

            median = float(
                np.median(values)
            )

            mad = float(
                np.median(
                    np.abs(
                        values - median
                    )
                )
            )

            for (
                experiment,
                value,
            ), score in zip(
                valid_entries,
                robust_scores,
            ):
                if abs(float(score)) < threshold:
                    continue

                output_rows.append({
                    "experiment": experiment,
                    "trajectory_type": (
                        trajectory_type
                    ),
                    "metric": metric,
                    "value": value,
                    "group_median": median,
                    "group_mad": mad,
                    "robust_z_score": (
                        float(score)
                    ),
                    "absolute_robust_z_score": (
                        abs(float(score))
                    ),
                    "direction": (
                        "above_group_median"
                        if score > 0.0
                        else "below_group_median"
                    ),
                })

    output_rows.sort(
        key=lambda row: float(
            row[
                "absolute_robust_z_score"
            ]
        ),
        reverse=True,
    )

    return output_rows


def strongest_correlations_with_metric(
    high_pairs: List[Dict[str, object]],
    target_metric: str,
    maximum_items: int = 5,
) -> List[Dict[str, object]]:
    """Seleciona as correlações mais fortes envolvendo uma métrica."""

    matching_pairs = [
        row
        for row in high_pairs
        if (
            row["metric_a"] == target_metric
            or row["metric_b"] == target_metric
        )
    ]

    return matching_pairs[
        :maximum_items
    ]


def format_number(
    value: object,
    decimals: int = 4,
) -> str:
    """Formata números para o relatório textual."""

    try:
        numeric_value = float(value)

    except (TypeError, ValueError):
        return str(value)

    if not math.isfinite(numeric_value):
        return "não disponível"

    return f"{numeric_value:.{decimals}f}"


def write_text_report(
    output_path: Path,
    rows: List[Dict[str, str]],
    quality_report: List[Dict[str, object]],
    high_pairs: List[Dict[str, object]],
    metric_ranking: List[Dict[str, object]],
    outlier_report: List[Dict[str, object]],
    correlation_threshold: float,
    outlier_threshold: float,
) -> None:
    """Produz um relatório textual resumindo a exploração."""

    groups = group_rows_by_trajectory(
        rows
    )

    missing_metrics = [
        row
        for row in quality_report
        if int(row["missing_count"]) > 0
    ]

    constant_metrics = [
        row
        for row in quality_report
        if row["is_constant"] == "true"
    ]

    report_lines = []

    report_lines.append(
        "RELATÓRIO EXPLORATÓRIO DAS MÉTRICAS DO RB23"
    )
    report_lines.append(
        "=" * 60
    )
    report_lines.append("")

    report_lines.append(
        f"Ensaios analisados: {len(rows)}"
    )

    for trajectory_type in sorted(
        groups.keys(),
        key=lambda value: (
            TRAJECTORY_ORDER.get(
                value,
                99,
            )
        ),
    ):
        report_lines.append(
            f"  {trajectory_type}: "
            f"{len(groups[trajectory_type])}"
        )

    report_lines.append("")
    report_lines.append(
        "1. QUALIDADE DOS DADOS"
    )
    report_lines.append(
        "-" * 60
    )

    if missing_metrics:
        report_lines.append(
            "Foram encontradas métricas com valores ausentes:"
        )

        for row in missing_metrics:
            report_lines.append(
                f"  - {row['metric']}: "
                f"{row['missing_count']} valor(es) ausente(s)"
            )
    else:
        report_lines.append(
            "Não foram encontrados valores numéricos ausentes."
        )

    if constant_metrics:
        report_lines.append("")
        report_lines.append(
            "Métricas constantes ou sem variabilidade:"
        )

        for row in constant_metrics:
            report_lines.append(
                f"  - {row['metric']}"
            )
    else:
        report_lines.append(
            "Nenhuma métrica numérica relevante foi constante."
        )

    report_lines.append("")
    report_lines.append(
        "2. MÉTRICAS COM MAIOR SEPARAÇÃO ENTRE GRUPOS"
    )
    report_lines.append(
        "-" * 60
    )

    for row in metric_ranking[:10]:
        report_lines.append(
            f"{row['rank']:>2}. {row['metric']}: "
            f"eta²={format_number(row['eta_squared'])}; "
            f"menor média={row['lowest_mean_group']}; "
            f"maior média={row['highest_mean_group']}"
        )

    report_lines.append("")
    report_lines.append(
        "Observação: o ranking é descritivo. "
        "Com poucas repetições por grupo, ele não deve ser "
        "interpretado isoladamente como evidência inferencial."
    )

    report_lines.append("")
    report_lines.append(
        "3. REDUNDÂNCIA ENTRE MÉTRICAS"
    )
    report_lines.append(
        "-" * 60
    )

    report_lines.append(
        "Pares com |r| maior ou igual a "
        f"{correlation_threshold:.2f}: {len(high_pairs)}"
    )

    for row in high_pairs[:15]:
        report_lines.append(
            f"  - {row['metric_a']} × {row['metric_b']}: "
            f"r={format_number(row['pearson_r'])}"
        )

    report_lines.append("")
    report_lines.append(
        "Correlações fortes indicam que duas métricas podem "
        "estar descrevendo aspectos muito semelhantes, mas a decisão "
        "de manter ou remover uma métrica deve considerar também sua "
        "interpretação física."
    )

    report_lines.append("")
    report_lines.append(
        "4. RELAÇÕES COM O ERRO DE POSIÇÃO"
    )
    report_lines.append(
        "-" * 60
    )

    for target_metric in [
        "rmse_position_m",
        "final_position_error_m",
        "rmse_position_per_meter",
    ]:
        report_lines.append(
            f"Correlações fortes envolvendo {target_metric}:"
        )

        matches = strongest_correlations_with_metric(
            high_pairs,
            target_metric,
        )

        if not matches:
            report_lines.append(
                "  - Nenhuma acima do limiar adotado."
            )
        else:
            for row in matches:
                other_metric = (
                    row["metric_b"]
                    if row["metric_a"] == target_metric
                    else row["metric_a"]
                )

                report_lines.append(
                    f"  - {other_metric}: "
                    f"r={format_number(row['pearson_r'])}"
                )

    report_lines.append("")
    report_lines.append(
        "5. POSSÍVEIS OUTLIERS"
    )
    report_lines.append(
        "-" * 60
    )

    report_lines.append(
        "Limiar do escore robusto: "
        f"{outlier_threshold:.2f}"
    )

    if not outlier_report:
        report_lines.append(
            "Nenhum valor foi sinalizado pelo critério adotado."
        )
    else:
        for row in outlier_report[:20]:
            report_lines.append(
                f"  - {row['experiment']} | "
                f"{row['metric']}={format_number(row['value'])} | "
                f"escore robusto="
                f"{format_number(row['robust_z_score'])}"
            )

    report_lines.append("")
    report_lines.append(
        "Um valor sinalizado não deve ser excluído automaticamente. "
        "Ele apenas merece inspeção conjunta com os registros do "
        "experimento e com os gráficos correspondentes."
    )

    report_lines.append("")
    report_lines.append(
        "6. ORIENTAÇÃO PARA A PRÓXIMA ETAPA"
    )
    report_lines.append(
        "-" * 60
    )

    report_lines.extend([
        "A seleção final das métricas deve considerar:",
        "  - interpretação física clara;",
        "  - baixa redundância;",
        "  - capacidade de representar precisão média;",
        "  - capacidade de representar pior caso;",
        "  - capacidade de representar deriva acumulada;",
        "  - comparabilidade entre percursos de comprimentos diferentes;",
        "  - espaço disponível no artigo.",
        "",
        "Nenhuma decisão de exclusão ou seleção foi executada "
        "automaticamente por este script.",
    ])

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Função principal."""

    args = parse_arguments()

    master_path = Path(
        args.master
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    if not master_path.exists():
        raise FileNotFoundError(
            f"A tabela mestre não foi encontrada: {master_path}"
        )

    if not (
        0.0
        <= args.correlation_threshold
        <= 1.0
    ):
        raise ValueError(
            "O limiar de correlação deve estar entre 0 e 1."
        )

    if args.outlier_threshold <= 0.0:
        raise ValueError(
            "O limiar de outlier deve ser maior que zero."
        )

    fieldnames, rows = read_master_table(
        master_path
    )

    numeric_columns = identify_numeric_columns(
        fieldnames,
        rows,
    )

    core_metrics = [
        metric
        for metric in DEFAULT_CORE_METRICS
        if metric in numeric_columns
    ]

    if not core_metrics:
        raise RuntimeError(
            "Nenhuma métrica principal foi encontrada na tabela mestre."
        )

    print()
    print("=" * 70)
    print("RB23 EXPLORATORY STATISTICAL ANALYSIS")
    print("=" * 70)
    print(f"Tabela mestre: {master_path}")
    print(f"Ensaios: {len(rows)}")
    print(f"Colunas numéricas: {len(numeric_columns)}")
    print(f"Métricas principais: {len(core_metrics)}")
    print()

    quality_report = compute_data_quality(
        rows,
        numeric_columns,
    )

    correlation_matrix, high_pairs = (
        compute_correlation_outputs(
            rows,
            core_metrics,
            args.correlation_threshold,
        )
    )

    group_comparison = compute_group_comparison(
        rows,
        core_metrics,
    )

    metric_ranking = compute_metric_ranking(
        rows,
        core_metrics,
    )

    outlier_report = compute_outlier_report(
        rows,
        core_metrics,
        args.outlier_threshold,
    )

    quality_path = (
        output_dir
        / "data_quality_report.csv"
    )

    write_csv(
        quality_path,
        quality_report,
        [
            "metric",
            "row_count",
            "valid_count",
            "missing_count",
            "unique_count",
            "is_constant",
            "minimum",
            "maximum",
            "mean",
            "sample_std",
        ],
    )

    correlation_path = (
        output_dir
        / "correlation_matrix.csv"
    )

    write_csv(
        correlation_path,
        correlation_matrix,
        [
            "metric",
            *core_metrics,
        ],
    )

    high_pairs_path = (
        output_dir
        / "high_correlation_pairs.csv"
    )

    write_csv(
        high_pairs_path,
        high_pairs,
        [
            "metric_a",
            "metric_b",
            "pearson_r",
            "absolute_r",
            "sample_count",
            "relationship",
        ],
    )

    group_comparison_path = (
        output_dir
        / "group_comparison.csv"
    )

    write_csv(
        group_comparison_path,
        group_comparison,
        [
            "metric",
            "trajectory_type",
            "trial_count",
            "mean",
            "sample_std",
            "median",
            "minimum",
            "maximum",
            "range",
        ],
    )

    ranking_path = (
        output_dir
        / "metric_ranking.csv"
    )

    write_csv(
        ranking_path,
        metric_ranking,
        [
            "rank",
            "metric",
            "sample_count",
            "eta_squared",
            "separation_ratio",
            "lowest_mean_group",
            "highest_mean_group",
            "straight_mean",
            "square_mean",
            "random_mean",
            "between_sum_squares",
            "within_sum_squares",
        ],
    )

    outlier_path = (
        output_dir
        / "outlier_report.csv"
    )

    write_csv(
        outlier_path,
        outlier_report,
        [
            "experiment",
            "trajectory_type",
            "metric",
            "value",
            "group_median",
            "group_mad",
            "robust_z_score",
            "absolute_robust_z_score",
            "direction",
        ],
    )

    report_path = (
        output_dir
        / "exploratory_report.txt"
    )

    write_text_report(
        report_path,
        rows,
        quality_report,
        high_pairs,
        metric_ranking,
        outlier_report,
        args.correlation_threshold,
        args.outlier_threshold,
    )

    print("Arquivos gerados:")

    for output_path in [
        quality_path,
        correlation_path,
        high_pairs_path,
        group_comparison_path,
        ranking_path,
        outlier_path,
        report_path,
    ]:
        print(f"  {output_path}")

    print()
    print(
        "Pares altamente correlacionados: "
        f"{len(high_pairs)}"
    )

    print(
        "Possíveis observações atípicas: "
        f"{len(outlier_report)}"
    )

    print()
    print("Análise exploratória concluída.")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
