#!/usr/bin/env bash
#SBATCH --job-name=ising-reference
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=ising-reference-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load gcc/13.3.0 openmpi/5.0.5 python/3.11.9 cmake/3.29.4
source "${ISING_VENV:-.venv-carc}/bin/activate"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
if [[ "${1:?sample or report required}" == sample ]]; then
    export OMP_NUM_THREADS=2
    build="build/reference-${SLURM_JOB_ID}"
    root="results/step8_9/reference_job_${SLURM_JOB_ID}"
    cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$(command -v mpicxx)"
    cmake --build "$build" --parallel 4
    python scripts/run_reference.py sample --config "${2:?config required}" \
        --binary "$build/ising" --out "$root"
    mkdir "$root/source"
    cp scripts/*.py "$root/source/"
    cp "${2}" "$root/source/study-config.json"
    python -m pip freeze > "$root/source/python-packages.txt"
else
    export OMP_NUM_THREADS=1
    python "${2:?reference root required}/source/run_reference.py" report --input "$2"
fi
