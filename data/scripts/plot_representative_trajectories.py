#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OPTITRACK_COLOR = "#0072B2"
DEAD_RECKONING_COLOR = "#D55E00"
GRID_COLOR = "#D0D0D0"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the publication-ready RB23 representative trajectory figure."
    )
    parser.add_argument(
        "--straight",
        type=Path,
        default=Path("processed_data/trial03_straight_comparison.csv"),
    )
    parser.add_argument(
        "--square",
        type=Path,
        default=Path("processed_data/trial03_square_comparison.csv"),
    )
    parser.add_argument(
        "--random",
        type=Path,
        default=Path("processed_data/trial02_random_comparison.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("plots/rb23_representative_trajectories"),
        help="Output path without extension.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def read_csv(path: Path) -> Dict[str, np.ndarray]:
    required = [
        "dead_reckoning_x_m",
        "dead_reckoning_y_m",
        "optitrack_x_m",
        "optitrack_y_m",
    ]

    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV without header: {path}")

        missing = [c for c in required if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")

        values: Dict[str, List[float]] = {c: [] for c in required}
        for row_number, row in enumerate(reader, start=2):
            try:
                for column in required:
                    values[column].append(float(row[column]))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric value in {path}, row {row_number}"
                ) from exc

    arrays = {k: np.asarray(v, dtype=float) for k, v in values.items()}
    valid = np.ones(arrays[required[0]].shape, dtype=bool)

    for column in required:
        valid &= np.isfinite(arrays[column])

    if not np.any(valid):
        raise ValueError(f"No valid numeric samples found in {path}")

    return {k: v[valid] for k, v in arrays.items()}


def padded_limits(a: np.ndarray, b: np.ndarray, fraction: float = 0.08) -> Tuple[float, float]:
    values = np.concatenate([a, b])
    lower = float(values.min())
    upper = float(values.max())
    span = upper - lower
    if span == 0:
        span = 1.0
    pad = fraction * span
    return lower - pad, upper + pad

def square_limits(
    x1: np.ndarray,
    x2: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    padding_fraction: float = 0.08,
):
    x_values = np.concatenate([x1, x2])
    y_values = np.concatenate([y1, y2])

    x_min = float(x_values.min())
    x_max = float(x_values.max())
    y_min = float(y_values.min())
    y_max = float(y_values.max())

    x_center = 0.5 * (x_min + x_max)
    y_center = 0.5 * (y_min + y_max)

    x_span = x_max - x_min
    y_span = y_max - y_min

    span = max(x_span, y_span)

    if span == 0:
        span = 1.0

    half_span = 0.5 * span * (1.0 + 2.0 * padding_fraction)

    return (
        (x_center - half_span, x_center + half_span),
        (y_center - half_span, y_center + half_span),
    )


def plot_trial(ax, data, panel, title, trial):
    ox = data["optitrack_x_m"]
    oy = data["optitrack_y_m"]
    dx = data["dead_reckoning_x_m"]
    dy = data["dead_reckoning_y_m"]

    ax.plot(ox, oy, color=OPTITRACK_COLOR, linewidth=2.2,
            solid_capstyle="round", solid_joinstyle="round")
    ax.plot(dx, dy, color=DEAD_RECKONING_COLOR, linewidth=2.2,
            solid_capstyle="round", solid_joinstyle="round")

    start_x = (ox[0] + dx[0]) / 2
    start_y = (oy[0] + dy[0]) / 2

    ax.scatter(start_x, start_y, marker="o", s=52,
               facecolors="white", edgecolors="black",
               linewidths=1.4, zorder=5)

    ax.scatter(ox[-1], oy[-1], marker="^", s=68,
               color=OPTITRACK_COLOR, edgecolors="white",
               linewidths=0.7, zorder=5)

    ax.scatter(dx[-1], dy[-1], marker="^", s=68,
               color=DEAD_RECKONING_COLOR, edgecolors="white",
               linewidths=0.7, zorder=5)

    # ax.set_aspect("equal", adjustable="box") or use # ax.set_box_aspect(1)

    # ax.set_xlim(*padded_limits(ox, dx))
    # ax.set_ylim(*padded_limits(oy, dy)) or use the four lines below
    x_limits, y_limits = square_limits(ox, dx, oy, dy)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(r"$X$ (m)")
    ax.set_ylabel(r"$Y$ (m)")
    ax.set_title(rf"$\mathbf{{({panel})}}$ {title}" + "\n" + trial, pad=7)

    ax.grid(True, color=GRID_COLOR, linewidth=0.65, alpha=0.8)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#444444")


def main():
    args = parse_args()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    trials = [
        ("a", "Straight", "trial03_straight", read_csv(args.straight)),
        ("b", "Square", "trial03_square", read_csv(args.square)),
        ("c", "Random", "trial02_random", read_csv(args.random)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65))

    for ax, (panel, title, trial, data) in zip(axes, trials):
        plot_trial(ax, data, panel, title, trial)

    handles = [
        Line2D([0], [0], color=OPTITRACK_COLOR, linewidth=2.2, label="OptiTrack"),
        Line2D([0], [0], color=DEAD_RECKONING_COLOR, linewidth=2.2, label="Dead reckoning"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.2,
               markerfacecolor="white", markeredgecolor="black",
               markeredgewidth=1.2, label="Start"),
        Line2D([0], [0], marker="^", linestyle="None", markersize=6.8,
               markerfacecolor="#555555", markeredgecolor="white",
               markeredgewidth=0.6, label="End"),
    ]

    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.015), columnspacing=1.6,
               handlelength=2.4)

    fig.subplots_adjust(left=0.075, right=0.995, top=0.91,
                        bottom=0.24, wspace=0.34)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    png_path = args.output.with_suffix(".png")
    pdf_path = args.output.with_suffix(".pdf")

    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight",
                pad_inches=0.03, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight",
                pad_inches=0.03, facecolor="white")
    plt.close(fig)

    print(f"Generated: {png_path}")
    print(f"Generated: {pdf_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from exc
