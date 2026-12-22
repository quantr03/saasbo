#!/bin/bash
#SBATCH --job-name=mech-kernel-dim
#SBATCH --account=aalto_users
#SBATCH --partition=batch-csl,batch-skl,batch-milan
#SBATCH --array=0-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# The kernel matrix and the hyperparameter gradient against the dimension, part of the exploratory
# mechanism analyses (outside the preregistered SQ1 to SQ3): one task per cell, written to
# $OUT/parts_kernel_dim/. No run is read. run_kernel_dim_figures.sbatch makes the tables. Submit from
# $REPO, the worktree of feat/mechanism-analyses, so that logs/ resolves:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# Smoke (additive-amplitude, D = 10 and 100, n = 20 and 100, one repetition; writes to out/smoke-<stamp>/):
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp>,SMOKE=1 --array=0 sagp_analysis/mechanism/run_kernel_dim.sbatch
# Full:
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp> sagp_analysis/mechanism/run_kernel_dim.sbatch
set -eo pipefail

for shared in "$WRKDIR/saasbo" "$WRKDIR/saasbo-bencher"; do
    if [ -z "${REPO:-}" ] || [ "$(readlink -f "$REPO")" = "$(readlink -f "$shared")" ]; then
        echo "set REPO to the worktree of feat/mechanism-analyses, not to a checkout that holds runs" >&2
        exit 2
    fi
done
if [ -z "${STAMP:-}" ]; then
    echo "set STAMP, the name of the output directory" >&2
    exit 2
fi
SMOKE="${SMOKE:-0}"
OUT="$REPO/sagp_analysis/mechanism/out/$STAMP"
smoke=()
if [ "$SMOKE" = 1 ]; then
    OUT="$REPO/sagp_analysis/mechanism/out/smoke-$STAMP"
    smoke=(--smoke)
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

echo "node: $(hostname)  start: $(date -Is)  repo: $REPO at $(git -C "$REPO" rev-parse --short HEAD)"

# The order of CELL_DIRS in common.py.
CELLS=(additive-amplitude additive-lengthscale product-amplitude product-lengthscale)
i=$SLURM_ARRAY_TASK_ID
if (( i > 3 )); then
    echo "task $i has no work: the array is 0-3" >&2
    exit 2
fi

cd "$REPO"
python sagp_analysis/mechanism/kernel_dim.py rows --out "$OUT" --cell "${CELLS[i]}" "${smoke[@]}"
echo "end: $(date -Is)"
