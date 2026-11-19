#!/usr/bin/env python3
"""Step 4/5 acceptance: OpenMP statistics and MPI temperature ownership.

Run after building with MPI and OpenMP: python3 scripts/check_hybrid.py
Requires NumPy (also used by exact_enumeration.py) and mpirun.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from exact_enumeration import enumerate_states, exact_averages
from validate_serial import blocked_se


def rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def check_openmp(binary, directory):
    energy, abs_m, n = enumerate_states(4)
    m_ref, e_ref = exact_averages(energy, abs_m, n, 2.27)
    for threads in (1, 2, 4, 8):
        path = directory / f"omp_{threads}.csv"
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(threads)
        subprocess.run([binary, "--L", "4", "--T", "2.27", "--burnin", "20000",
                        "--sweeps", "200000", "--seed", "2026", "--task-id", "4",
                        "--out", str(path)], check=True, env=env)
        data = rows(path)
        if len(data) != 200000:
            raise AssertionError(f"{threads} threads: wrong sample count")
        for field, ref in (("abs_m", m_ref), ("e", e_ref)):
            values = [float(row[field]) for row in data]
            mean = sum(values) / len(values)
            se = blocked_se(values)
            z = abs(mean - ref) / se
            if not math.isfinite(z) or z >= 5:
                raise AssertionError(f"{threads} threads: {field} differs from exact by {z:.2f} SE")
            print(f"OpenMP {threads} thread(s): {field}={mean:.6f}, exact={ref:.6f}, z={z:.2f}")


def check_mpi(binary, mpirun, directory):
    temps = [1.5, 1.9, 2.1, 2.2, 2.27, 2.35, 2.5, 2.9, 3.5]
    for ranks in (1, 2, 4, 8):
        out = directory / f"mpi_{ranks}"
        config = directory / f"mpi_{ranks}.json"
        config.write_text(json.dumps({
            "L": 4, "init": "rand", "q": 0.5, "master_seed": 2026,
            "burnin_sweeps": 1000, "pilot_sweeps": 2000,
            "temperatures": [{"temperature_id": i, "T": t} for i, t in enumerate(temps)],
            "output_dir": str(out),
        }))
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        subprocess.run([mpirun, "-np", str(ranks), binary, "--config", str(config)],
                       check=True, env=env)
        summary = rows(out / "summary.csv")
        ids = {int(row["temperature_id"]) for row in summary}
        if len(summary) != len(temps) or ids != set(range(len(temps))):
            raise AssertionError(f"{ranks} ranks: missing or duplicate temperature IDs")
        for row in summary:
            task_id = int(row["temperature_id"])
            if int(row["rank"]) != task_id % ranks:
                raise AssertionError(f"{ranks} ranks: wrong owner for temperature {task_id}")
            if len(rows(out / f"T_id_{task_id}.csv")) != 2000:
                raise AssertionError(f"{ranks} ranks: wrong sample count for {task_id}")
        print(f"MPI {ranks} rank(s): all 9 independent temperature chains collected")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="build/ising")
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())
    features = subprocess.check_output([binary, "--build-info"], text=True).strip()
    if "openmp=1" not in features or "mpi=1" not in features:
        raise SystemExit(f"build/ising must enable MPI and OpenMP; found {features}")
    with tempfile.TemporaryDirectory(prefix="ising_hybrid_check_") as temp:
        directory = Path(temp)
        check_openmp(binary, directory)
        check_mpi(binary, args.mpirun, directory)
    print("OpenMP and MPI checks passed")


if __name__ == "__main__":
    main()
