#!/usr/bin/env python3
"""Plot strong-scaling results and check the summary against the raw timings."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot_scaling(directory, figure):
    config = json.loads((directory / "study.json").read_text())["config"]
    layouts = {tuple(pair) for pair in config["layouts"]}
    seeds = config["trial_seeds"]
    timings = defaultdict(dict)
    for row in read_csv(directory / "trials.csv"):
        layout = (int(row["ranks"]), int(row["threads"]))
        trial = int(row["trial"])
        wall = float(row["max_rank_seconds"])
        elapsed = float(row["launcher_wall_seconds"])
        if (layout not in layouts or not 1 <= trial <= len(seeds) or trial in timings[layout]
                or int(row["seed"]) != seeds[trial - 1] or int(row["cores"]) != math.prod(layout)
                or not math.isfinite(wall) or wall <= 0
                or not math.isfinite(elapsed) or elapsed < wall):
            raise ValueError(f"invalid or repeated trial: {row}")
        timings[layout][trial] = wall
    if timings.keys() != layouts or any(len(runs) != len(seeds) for runs in timings.values()):
        raise ValueError("trial matrix is incomplete")

    baseline = median(timings[(1, 1)].values())
    summary = {}
    for row in read_csv(directory / "summary.csv"):
        ranks, threads = layout = (int(row["ranks"]), int(row["threads"]))
        if layout not in layouts or layout in summary:
            raise ValueError(f"unexpected or repeated summary layout: {layout}")
        cores = ranks * threads
        times = timings[layout].values()
        wall = median(times)
        speedup = baseline / wall
        expected = dict(cores=cores, trials=len(seeds), median_seconds=wall,
                        min_seconds=min(times), max_seconds=max(times), speedup=speedup,
                        efficiency=speedup / cores, median_core_seconds=cores * wall)
        for field, value in expected.items():
            if not math.isclose(float(row[field]), value, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{layout} {field}: summary differs from saved trials")
        summary[layout] = expected
    if summary.keys() != layouts:
        raise ValueError("summary matrix is incomplete")

    fig, (runtime, scaling) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    max_cores = max(row["cores"] for row in summary.values())
    styles = [("MPI only", lambda r, t: t == 1, "o-", "#0072B2"),
              ("OpenMP only", lambda r, t: r == 1, "s--", "#D55E00"),
              ("Hybrid", lambda r, t: r > 1 and t > 1, "^", "#009E73")]
    for label, include, marker, color in styles:
        selected = sorted((pair, row) for pair, row in summary.items() if include(*pair))
        if not selected:
            continue
        selected.sort(key=lambda entry: entry[1]["cores"])
        cores = [row["cores"] for _, row in selected]
        wall = [row["median_seconds"] for _, row in selected]
        err = [[row["median_seconds"] - row["min_seconds"] for _, row in selected],
               [row["max_seconds"] - row["median_seconds"] for _, row in selected]]
        runtime.errorbar(cores, wall, yerr=err, fmt=marker, color=color, capsize=3, label=label)
        scaling.plot(cores, [row["speedup"] for _, row in selected], marker, color=color, label=label)
        if label == "Hybrid":
            for (ranks, threads), row in selected:
                at_edge = row["cores"] == max_cores
                offset = (-6 if at_edge else 6, 5 if ranks <= 2 else -12)
                scaling.annotate(f"{ranks}×{threads}", (row["cores"], row["speedup"]),
                                 textcoords="offset points", xytext=offset, fontsize=8,
                                 ha="right" if at_edge else "left")
    scaling.plot([1, max_cores], [1, max_cores], ":", color="#666666", label="Ideal")
    for axis in (runtime, scaling):
        axis.set_xlabel("CPU cores")
        axis.set_xticks(sorted({row["cores"] for row in summary.values()}))
        axis.grid(axis="y", alpha=0.25)
    runtime.set(ylabel="Max rank wall time (s)", title="Median and trial range")
    scaling.set(ylabel="Speedup vs. 1 rank × 1 thread", title="Strong scaling")
    scaling.legend(loc="upper left")
    fig.suptitle(f"L={config['L']} · {len(config['temperatures'])} temperatures · {len(seeds)} trials per layout")
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    print(f"Verified {len(layouts) * len(seeds)} timings and wrote {figure}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="scaling result directory")
    parser.add_argument("--out", type=Path, required=True, help="output PNG path")
    args = parser.parse_args()
    plot_scaling(args.input, args.out)


if __name__ == "__main__":
    main()
