#!/usr/bin/env bash
# One-command correctness check for the serial core (Steps 1-3).
# Reproduces: exact L=4 reference -> MC runs on the 9-point grid -> comparison.
# This is the "preliminary repo" demo: `bash scripts/run_validation.sh`.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1  # validate the unchanged serial baseline

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j >/dev/null
echo "build OK"

mkdir -p results/val_L4
python3 scripts/exact_enumeration.py --L 4 --grid --out results/exact_L4.csv

tid=0
for T in 1.5 1.9 2.1 2.2 2.27 2.35 2.5 2.9 3.5; do
  ./build/ising --L 4 --T "$T" --burnin 20000 --sweeps 500000 \
    --seed 2026 --task-id "$tid" --init rand --out "results/val_L4/T_$T.csv"
  tid=$((tid+1))
done

python3 scripts/validate_serial.py --exact results/exact_L4.csv \
  --production "results/val_L4/*.csv"
