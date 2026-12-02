#!/usr/bin/env bash
# Sampling/controller stage only. Reporting gets a separate one-CPU allocation.
#SBATCH --job-name=ising-d-sample
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=ising-d-sample-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load gcc/13.3.0 openmpi/5.0.5 python/3.11.9 cmake/3.29.4
source "${ISING_VENV:-.venv-carc}/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
root="results/d_split/job_${SLURM_JOB_ID}"
config="${1:?config required}"
rep="${2:?repeat required}"
build="build/d-split-${SLURM_JOB_ID}"
hostname
scontrol show job "$SLURM_JOB_ID"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$(command -v mpicxx)"
cmake --build "$build" --parallel 4
python -m compileall -q scripts
python scripts/run_experiment.py --config "$config" --binary "$build/ising" \
    --out "$root" --rep "$rep" --launcher srun
mkdir "$root/source"
cp scripts/*.py scripts/carc_d_sample.sbatch scripts/carc_d_report.sbatch "$root/source/"
cp "$config" "$root/source/job-config.json"
cp configs/diagnostics.json "$root/source/"
git rev-parse HEAD > "$root/source/commit.txt"
git diff > "$root/source/changes.patch"
python -m pip freeze > "$root/source/python-packages.txt"
printf 'D SAMPLING PASSED; separate one-CPU reporting job follows.\n'
