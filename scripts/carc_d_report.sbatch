#!/usr/bin/env bash
# Submit with an afterok dependency on its sampling job.
#SBATCH --job-name=ising-d-report
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=ising-d-report-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module purge
module load gcc/13.3.0 python/3.11.9
source "${ISING_VENV:-.venv-carc}/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
root="${1:?sampling output root required}"
python - "$root" <<'PY'
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads((root/'manifest.json').read_text())
if manifest['status'] != 'production_complete':
    raise ValueError('sampling did not complete')
if int(os.environ['SLURM_CPUS_ON_NODE']) != 1:
    raise ValueError('report stage must reserve exactly one CPU')
path = root/'report_job.json'
with path.open('x') as stream:
    json.dump(dict(job_id=os.environ['SLURM_JOB_ID'], sample_job_id=manifest['slurm_job_id'],
                   reserved_cpus=1), stream, indent=2)
PY
python "$root/source/analyze_experiment.py" --input "$root"
printf 'D SINGLE-CPU REPORT PASSED\n'
printf 'After both jobs complete: reconcile_job_cost.py, then analyze_experiment.py --refresh-costs.\n'
