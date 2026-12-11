#!/usr/bin/env bash
#SBATCH --job-name=ising-step10
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=ising-step10-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load gcc/13.3.0 openmpi/5.0.5 python/3.11.9 cmake/3.29.4
source "${ISING_VENV:-.venv-carc}/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1

root="results/step10/job_${SLURM_JOB_ID}"
build="build/step10-${SLURM_JOB_ID}"
mkdir -p "$root"
{
    hostname
    lscpu
    scontrol show job "$SLURM_JOB_ID"
    module -t list
    mpirun --version
    g++ --version
    python -m pip freeze
} > "$root/environment.txt" 2>&1
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$(command -v mpicxx)"
cmake --build "$build" --parallel 4
"$build/ising" --build-info | tee "$root/build-info.txt"
python scripts/run_scaling.py --binary "$build/ising" --out "$root/scaling"
tar -czf "$root/strong_scaling.tar.gz" -C "$root" \
    environment.txt build-info.txt scaling/study.json scaling/trials.csv scaling/summary.csv
echo "Strong scaling complete: $root/strong_scaling.tar.gz"
