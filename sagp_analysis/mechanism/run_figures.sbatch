#!/bin/bash
#SBATCH --job-name=mech-figures
#SBATCH --account=aalto_users
#SBATCH --partition=batch-csl,batch-skl,batch-milan
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#
# Tables, report and figures of the exploratory mechanism analyses (outside the preregistered SQ1 to
# SQ3), from the parts that run_tierA.sbatch and run_infogain.sbatch wrote: tables/, verdicts.csv,
# REPORT.md, summary.json and figures/ in $OUT. Submit from $REPO, the worktree of
# feat/mechanism-analyses, so that logs/ resolves, with the ids of the two array jobs:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# Smoke (reads and writes out/smoke-<stamp>/):
#   sbatch --dependency=afterok:<tierA id>:<infogain id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp>,SMOKE=1 sagp_analysis/mechanism/run_figures.sbatch
# Full:
#   sbatch --dependency=afterok:<tierA id>:<infogain id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp> sagp_analysis/mechanism/run_figures.sbatch
# RUNS and BENCH are the roots that the output must not lie in; no run is read. FIG_PY overrides the
# interpreter of the figures, which need pandas and matplotlib.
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
RUNS="${RUNS:-$WRKDIR/saasbo/runs}"
BENCH="${BENCH:-$WRKDIR/saasbo-bencher/runs_bencher}"
SMOKE="${SMOKE:-0}"
FIG_PY="${FIG_PY:-$WRKDIR/sagp_analysis/2026-09-12-1428/venv/bin/python}"
OUT="$REPO/sagp_analysis/mechanism/out/$STAMP"
if [ "$SMOKE" = 1 ]; then
    OUT="$REPO/sagp_analysis/mechanism/out/smoke-$STAMP"
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

echo "node: $(hostname)  start: $(date -Is)  repo: $REPO at $(git -C "$REPO" rev-parse --short HEAD)"

cd "$REPO"
# merge requires the roots of the runs, only to check that $OUT lies in neither.
python sagp_analysis/mechanism/tier_a.py merge --out "$OUT" --repo "$REPO" --runs "$RUNS" "$BENCH"
python sagp_analysis/mechanism/report.py --out "$OUT" --repo "$REPO"
"$FIG_PY" sagp_analysis/mechanism/figures.py "$OUT"
echo "end: $(date -Is)"
