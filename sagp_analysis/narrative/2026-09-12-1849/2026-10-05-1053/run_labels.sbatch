#!/bin/bash
#SBATCH --job-name=narr-labels
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053/logs/labels-%j.out
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
N=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053
echo "node: $(hostname) start: $(date -Is) repo HEAD: $(git -C /scratch/work/tranq8/saasbo rev-parse --short HEAD)"
/scratch/work/tranq8/sagp_analysis/2026-09-12-1428/venv/bin/python $N/compute_labels.py $N
echo "end: $(date -Is)"
