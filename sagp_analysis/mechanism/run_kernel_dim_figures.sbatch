#!/bin/bash
#SBATCH --job-name=mech-kernel-dim-figures
#SBATCH --account=aalto_users
#SBATCH --partition=batch-csl,batch-skl,batch-milan
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#
# Tables of the kernel against the dimension, part of the exploratory mechanism analyses (outside the
# preregistered SQ1 to SQ3), from what run_kernel_dim.sbatch wrote to $OUT/parts_kernel_dim/, then the
# report and the figures again: the *kernel_dim* tables, verdicts.csv, REPORT.md, summary.json and
# figures/ in $OUT. The Tier A and Tier B tables that $OUT holds stay as they are, since tier_a.py merge is
# not run. Submit from $REPO, the worktree of feat/mechanism-analyses, so that logs/ resolves, with the id
# of the array job:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# Chain the table jobs that write into one stamp (run_acq_tables, run_kernel_dim_figures, run_profile), never
# two at once: each rewrites the report and all figures.
# Smoke (reads and writes out/smoke-<stamp>/):
#   sbatch --dependency=afterok:<kernel_dim id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp>,SMOKE=1 sagp_analysis/mechanism/run_kernel_dim_figures.sbatch
# Full, into the stamp of the Tier A tables, whose fits the check of the prior draws reads:
#   sbatch --dependency=afterok:<kernel_dim id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp> sagp_analysis/mechanism/run_kernel_dim_figures.sbatch
# FIG_PY overrides the interpreter of the figures, which need pandas and matplotlib.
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
FIG_PY="${FIG_PY:-$WRKDIR/sagp_analysis/2026-09-12-1428/venv/bin/python}"
OUT="$REPO/sagp_analysis/mechanism/out/$STAMP"
if [ "$SMOKE" = 1 ]; then
    OUT="$REPO/sagp_analysis/mechanism/out/smoke-$STAMP"
elif [ ! -d "$OUT/tables" ]; then
    echo "$OUT holds no tables/: STAMP must name the output of the Tier A jobs" >&2
    exit 2
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

echo "node: $(hostname)  start: $(date -Is)  repo: $REPO at $(git -C "$REPO" rev-parse --short HEAD)"

cd "$REPO"
python sagp_analysis/mechanism/kernel_dim.py merge --out "$OUT"
python sagp_analysis/mechanism/report.py --out "$OUT" --repo "$REPO"
"$FIG_PY" sagp_analysis/mechanism/figures.py "$OUT"
echo "end: $(date -Is)"
