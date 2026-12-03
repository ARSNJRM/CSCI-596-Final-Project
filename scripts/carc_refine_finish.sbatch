#!/usr/bin/env bash
#SBATCH --job-name=ising-d-refined
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=ising-d-refined-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load gcc/13.3.0 python/3.11.9
source "${ISING_VENV:-.venv-carc}/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
python scripts/refine_reference.py finish --out "${1:?refinement root required}"
