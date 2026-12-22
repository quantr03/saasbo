#!/bin/bash
#SBATCH --job-name=mech-tierA
#SBATCH --account=aalto_users
#SBATCH --partition=batch-csl,batch-skl,batch-milan
#SBATCH --array=0-10
#SBATCH --cpus-per-task=2
# The lasso-dna task (10) used 15.3 GiB when it was measured; the others need less.
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out
#
# The Tier A tables of the exploratory mechanism analyses (outside the preregistered SQ1 to SQ3): one
# task per objective family (0-7) and per Bencher task (8-10), written to $OUT/parts/. The runs are only
# read. Submit from $REPO, the worktree of feat/mechanism-analyses, so that logs/ resolves:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# Smoke (aligned3, seed 0, three methods; writes to out/smoke-<stamp>/):
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp>,SMOKE=1 --array=0 sagp_analysis/mechanism/run_tierA.sbatch
# Full:
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp> sagp_analysis/mechanism/run_tierA.sbatch
# RUNS and BENCH override the roots of the synthetic and the Bencher runs.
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

# The order of FAMILIES and BENCH_TASKS in common.py.
FAMILIES=(aligned3 aligned10 anti_aligned decoupled interaction_g0.00 interaction_g0.25 interaction_g0.50 interaction_g0.75)
BENCH_TASKS=(rover mopta08 lasso-dna)
i=$SLURM_ARRAY_TASK_ID
if (( i < 8 )); then
    scope=(--runs "$RUNS" --family "${FAMILIES[i]}")
elif (( i < 11 )); then
    scope=(--runs "$BENCH" --bench-task "${BENCH_TASKS[i - 8]}")
else
    echo "task $i has no work: the array is 0-10" >&2
    exit 2
fi

cd "$REPO"
python sagp_analysis/mechanism/tier_a.py tables "${scope[@]}" --out "$OUT" --repo "$REPO" "${smoke[@]}"
echo "end: $(date -Is)"
