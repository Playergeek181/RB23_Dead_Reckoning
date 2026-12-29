"""Generate LaTeX tables for the paper from runs/review_*.json (no hand-copied numbers)."""
import json
import os
import sys

import numpy as np

OUT = "paper/generated"
os.makedirs(OUT, exist_ok=True)
LABEL = {"dr_wheels": "Wheel DR", "dr_calibrated": "Calibrated DR", "dr_rotation": "DR + rot.\\ heading",
         "tuned_fusion": "Tuned fusion DR", "cnn_wheel": "CNN, wheel res.", "cnn_rot": "CNN, rot.\\ res."}
ORDER = list(LABEL)


def bold(vals, i, fmt):
    s = fmt % vals[i]
    return "\\textbf{%s}" % s if np.isclose(vals[i], min(vals), atol=5e-4) else s


def main_table(d):
    pr = d["per_run"]
    names = sorted(pr["dr_wheels"])
    cols = {}
    for m in ORDER:
        kinds = [np.mean([pr[m][n]["ate"] for n in names if n.endswith(k)]) for k in ("straight", "square", "random")]
        allv = np.array([pr[m][n]["ate"] for n in names])
        cols[m] = kinds + [allv.mean(), allv.std(ddof=1)] + [np.mean([pr[m][n][k] for n in names]) for k in ("ate_start", "final_pct", "rpe2", "rpe4", "rpe8")]
    keycols = [0, 1, 2, 3, 5, 6, 7, 8, 9]       # columns compared for bolding (skip the std column 4)
    lines = []
    for i, m in enumerate(ORDER):
        cells = []
        for j in keycols:
            vals = [cols[x][j] for x in ORDER]
            fmt = "%.1f" if j == 6 else "%.3f"
            cell = bold(vals, i, fmt)
            if j == 3:
                cell += " $\\pm$ %.3f" % cols[m][4]
            cells.append(cell)
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
    open(f"{OUT}/table_main_rows.tex", "w").write("\n".join(lines) + "\n")


def runs_table(d):
    pr = d["per_run"]
    ms = ["dr_wheels", "dr_rotation", "tuned_fusion", "cnn_wheel", "cnn_rot"]
    lines = []
    for n in sorted(pr["dr_wheels"]):
        ates = [pr[m][n]["ate"] for m in ms]
        cells = []
        for i, m in enumerate(ms):
            a = "%.3f" % ates[i]
            if np.isclose(ates[i], min(ates), atol=5e-4):
                a = "\\textbf{%s}" % a
            cells.append(f"{a}/{pr[m][n]['rpe4']:.3f}")
        lines.append(n.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    open(f"{OUT}/table_runs_rows.tex", "w").write("\n".join(lines) + "\n")


def type_table():
    if not os.path.exists("runs/review_type.json"):
        return
    d = json.load(open("runs/review_type.json"))["per_type"]
    for k in d:                                  # review_analysis.py names the wheel CNN "cnn_wheels"
        d[k]["cnn_wheel"] = d[k].pop("cnn_wheels")
    ms = ["dr_wheels", "dr_rotation", "tuned_fusion", "cnn_wheel", "cnn_rot"]
    lines = []
    for m in ms:
        cells = []
        for k in ("straight", "square", "random"):
            vals = [d[k][x][0] for x in ms]
            cells.append(bold(vals, ms.index(m), "%.3f") + f"/{d[k][m][1]:.3f}")
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
    open(f"{OUT}/table_type_rows.tex", "w").write("\n".join(lines) + "\n")


def abl_table():
    if not os.path.exists("runs/review_abl.json"):
        return
    d = json.load(open("runs/review_abl.json"))
    lines = [f"{k.replace('_', '\\_')} & ${v['ate']:.3f}\\pm{v['ate_sd']:.3f}$ & ${v['rpe']:.3f}\\pm{v['rpe_sd']:.3f}$ \\\\" for k, v in d.items()]
    open(f"{OUT}/table_abl_rows.tex", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    d = json.load(open("runs/review_trial.json"))
    main_table(d)
    runs_table(d)
    type_table()
    abl_table()
    print("tables written:", sorted(os.listdir(OUT)))
