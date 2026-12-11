#!/usr/bin/env python3
"""Plot pilot autocorrelation, frozen sweep counts, and diagnostic fallbacks."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="verified pilot diagnostic CSV")
    parser.add_argument("--out", type=Path, required=True, help="output PNG path")
    args = parser.parse_args()
    grouped = defaultdict(dict)
    with args.input.open(newline="") as stream:
        for row in csv.DictReader(stream):
            budget, tid, rep = (int(row[field]) for field in ("budget_core_s", "temperature_id", "rep"))
            rows = grouped[budget].setdefault(tid, {})
            if rep in rows:
                raise ValueError(f"duplicate pilot record for budget {budget}, temperature {tid}, repeat {rep}")
            rows[rep] = row
    budgets = sorted(grouped)
    if not budgets:
        raise ValueError("the diagnostics file has no pilot records")

    fig, axes = plt.subplots(3, len(budgets), sharex="col", sharey="row", squeeze=False,
                             height_ratios=(1, 1, 0.8), figsize=(5.8 * len(budgets), 7.7),
                             layout="constrained")
    temperature_grid = None
    strategies = (("Uniform", "uniform_sweeps", "#4C6185", "o"),
                  ("Variance", "variance_sweeps", "#D55E00", "s"),
                  ("Aware", "aware_sweeps", "#008577", "^"))
    for col, budget in enumerate(budgets):
        by_id = grouped[budget]
        groups = [list(by_id[tid].values()) for tid in sorted(by_id)]
        repeats = set(by_id[min(by_id)])
        if any(set(rows) != repeats for rows in by_id.values()):
            raise ValueError(f"budget {budget}: repeat coverage differs across temperatures")
        temps = [float(rows[0]["temperature"]) for rows in groups]
        if any(any(float(row["temperature"]) != t for row in rows) for rows, t in zip(groups, temps)):
            raise ValueError(f"budget {budget}: inconsistent temperatures")
        if temperature_grid is not None and temps != temperature_grid:
            raise ValueError("temperature grids differ across budgets")
        temperature_grid = temps
        x = np.arange(len(temps))

        ax_g, ax_sweeps, ax_fallback = axes[:, col]
        g = np.asarray([[float(row["g_used"]) for row in rows] for rows in groups])
        if np.any(~np.isfinite(g)) or np.any(g < 1):
            raise ValueError(f"budget {budget}: invalid used g")
        ax_g.fill_between(x, g.min(axis=1), g.max(axis=1), color="#7DB9B2", alpha=0.28,
                          label="Min–max across repeats")
        ax_g.plot(x, np.median(g, axis=1), "o-", color="#0E625F", label="Median used g")
        ax_g.set_yscale("log")
        ax_g.set_title(f"{budget} core-seconds · {len(repeats)} repeats", weight="bold")

        for label, field, color, marker in strategies:
            sweeps = [np.median([int(row[field]) for row in rows]) for rows in groups]
            if min(sweeps) <= 0:
                raise ValueError(f"budget {budget}: nonpositive production length")
            ax_sweeps.plot(x, sweeps, marker=marker, color=color, label=label, linewidth=1.8)
        ax_sweeps.set_yscale("log")

        for field, label, color, dx in (("g_status", "g fallback", "#5C4C9C", -0.18),
                                        ("v_status", "Variance fallback", "#CA7B24", 0.18)):
            counts = [sum(row[field] != "ok" for row in rows) for rows in groups]
            ax_fallback.bar(x + dx, counts, width=0.32, label=label, color=color)
        extensions = [sum(int(row["pilot_attempts"]) > 1 for row in rows) for rows in groups]
        ax_fallback.plot(x, extensions, "D--", color="#485269", markersize=4.5, label="Pilot extended")
        fallback_total = sum(row["g_status"] != "ok" or row["v_status"] != "ok"
                             for rows in groups for row in rows)
        ax_fallback.text(0.98, 0.91, f"Fallbacks: {fallback_total} of {g.size} records",
                         transform=ax_fallback.transAxes, ha="right", va="top", fontsize=8)
        ax_fallback.set_ylim(-0.2, len(repeats) + 0.35)
        ax_fallback.set_yticks(range(len(repeats) + 1))
        ax_fallback.set_xticks(x, [f"{temp:g}" for temp in temps])
        ax_fallback.set_xlabel("Temperature grid")
        for ax in axes[:, col]:
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)

    for index, label in enumerate(("Pilot g used in allocation", "Median production sweeps",
                                    "Repeats with event")):
        axes[index, 0].set_ylabel(label)
        axes[index, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Pilot diagnostics and frozen production allocations", weight="bold")
    fig.savefig(args.out, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Wrote {args.out} for {len(budgets)} budgets and {len(temperature_grid)} temperatures.")


if __name__ == "__main__":
    main()
