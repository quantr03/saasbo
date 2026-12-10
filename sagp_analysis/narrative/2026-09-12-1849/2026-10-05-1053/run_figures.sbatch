#!/bin/bash
#SBATCH --job-name=narr-figures
#SBATCH --time=00:15:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053/logs/figures-%j.out
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
N=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053
cp $N/rerun-stage4/figures/{regret_curves,final_regret_strip,diagnostics}.png $N/figures/
/scratch/work/tranq8/sagp_analysis/2026-09-12-1428/venv/bin/python $N/figures.py $N
