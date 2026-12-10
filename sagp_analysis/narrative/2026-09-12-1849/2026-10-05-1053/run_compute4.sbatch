#!/bin/bash
#SBATCH --job-name=narr-compute4
#SBATCH --time=00:10:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053/logs/compute4-%j.out
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
N=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053
PY=/scratch/work/tranq8/sagp_analysis/2026-09-12-1428/venv/bin/python
echo "node: $(hostname) start: $(date -Is) repo HEAD: $(git -C /scratch/work/tranq8/saasbo rev-parse --short HEAD)"
$PY -c "import numpy, scipy, pandas; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__)"
$PY $N/compute4.py $N
echo "end: $(date -Is)"
