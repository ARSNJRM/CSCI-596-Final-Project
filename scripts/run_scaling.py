#!/usr/bin/env python3
"""Measure fixed-work strong scaling, including sampler CSV writes."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
from time import perf_counter

from run_experiment import launcher, validate_run


def append_row(path, row):
    new = not path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/strong_scaling.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--launcher", choices=("srun", "mpirun"), default="srun")
    args = parser.parse_args()
    binary = args.binary.resolve()
    config = json.loads(args.config.read_text())
    layouts = [tuple(pair) for pair in config.pop("layouts")]
    seeds = config.pop("trial_seeds")
    order_seed = config.pop("order_seed")
    if ((1, 1) not in layouts or len(set(layouts)) != len(layouts)
            or any(min(layout) < 1 for layout in layouts) or len(set(seeds)) != len(seeds)
            or len(seeds) < 3):
        parser.error("need unique positive layouts with a 1x1 baseline and at least three trial seeds")
    features = subprocess.check_output([binary, "--build-info"], text=True).split()
    if not {"openmp=1", "mpi=1"} <= set(features):
        parser.error("the binary must support MPI and OpenMP")
    output = args.out.resolve()
    output.mkdir(parents=True)
    (output / "study.json").write_text(json.dumps({
        "config": json.loads(args.config.read_text()), "launcher": args.launcher,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "build_features": features, "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID")
    }, indent=2) + "\n")
    timings = {layout: [] for layout in layouts}
    rng = random.Random(order_seed)
    for trial, seed in enumerate(seeds, 1):
        order = layouts.copy()
        rng.shuffle(order)
        for ranks, threads in order:
            label = f"trial_{trial:02d}_{ranks}x{threads}"
            plan = output / f"{label}.json"
            plan.write_text(json.dumps(dict(config, master_seed=seed,
                                            output_dir=str(output / label)), indent=2) + "\n")
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE",
                       OMP_PLACES="cores", OMP_PROC_BIND="close")
            if args.launcher == "srun":
                prefix = launcher("srun", ranks, threads)
            else:
                prefix = ["mpirun", "--bind-to", "core", "--map-by", f"slot:PE={threads}",
                          "-np", str(ranks)]
            with (output / f"{label}.log").open("w") as log:
                start = perf_counter()
                subprocess.run([*prefix, str(binary), "--config", str(plan)], check=True,
                               env=env, stdout=log, stderr=subprocess.STDOUT)
                elapsed = perf_counter() - start
            rows = validate_run(plan, ranks, threads)
            rank_seconds = {float(row["max_rank_seconds"]) for row in rows}
            if len(rank_seconds) != 1:
                raise ValueError(f"{label}: inconsistent rank timings")
            wall = rank_seconds.pop()
            if not math.isfinite(wall) or wall <= 0:
                raise ValueError(f"{label}: invalid rank timing")
            timings[(ranks, threads)].append(wall)
            append_row(output / "trials.csv", dict(
                trial=trial, seed=seed, ranks=ranks, threads=threads, cores=ranks * threads,
                max_rank_seconds=wall, launcher_wall_seconds=elapsed))
            print(f"{label}: {wall:.3f} s (launcher {elapsed:.3f} s)", flush=True)
    baseline = median(timings[(1, 1)])
    for ranks, threads in layouts:
        times = timings[(ranks, threads)]
        seconds = median(times)
        cores = ranks * threads
        speedup = baseline / seconds
        append_row(output / "summary.csv", dict(
            ranks=ranks, threads=threads, cores=cores, trials=len(times),
            median_seconds=seconds, min_seconds=min(times), max_seconds=max(times),
            speedup=speedup, efficiency=speedup / cores, median_core_seconds=cores * seconds))


if __name__ == "__main__":
    main()
