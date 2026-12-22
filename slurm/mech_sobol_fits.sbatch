#!/bin/bash
#SBATCH --job-name=mech-sobol-fits
#SBATCH --account=aalto_users
#SBATCH --partition=gpu-h200-141g-short,gpu-h200-141g-m,gpu-h100-80g,gpu-a100-80g
#SBATCH --gpus=1
#SBATCH --array=0-7
# One task, stated: a node that hands out CPUs in hyperthread pairs (the GPU nodes) gives a task 2,
# and srun would otherwise start one copy of each fit per CPU, both writing the same directory.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# Tier C2 of the exploratory mechanism analyses (outside the preregistered SQ1 to SQ3): fit the four
# cells with the BO loop's sampler settings on Sobol designs of n = 30, 60, 100 and 200 points
# (sagp_analysis/mechanism/sobol_fits.py). Eight tasks, each looping the ten seeds: family
# FAMILIES[i / 4], cell CELLS[i % 4], so 40 fits per task and 320 in all. No stored run is read.
# The tasks may run on different GPU types; every row of fits.csv names its device.
# Re-submitting the array resumes it: a fit with its npz and its row is skipped, so --time is a
# checkpoint interval, not a deadline. A fit that raises does not stop the others: it leaves a row with
# the status `error`, and the task exits 1. It would raise again, so a re-submission skips it, unless
# RETRY_ERRORS=1 (for a failure of the node, such as a full GPU). Submit run_profile.sbatch with
# --dependency=afterany, not afterok, which one such fit would block for good; its check `fits_found`
# then says what is missing.
#
# Submit from $REPO, the worktree of feat/mechanism-analyses, so that logs/ resolves:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# Smoke (aligned3, additive-amplitude, seed 0, n = 30; writes to runs_mech/smoke/<short commit>/, the commit
# of $REPO when the job runs, so that a smoke after a change of the code fits again):
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism,SMOKE=1 --array=0 slurm/mech_sobol_fits.sbatch
# Full:
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism slurm/mech_sobol_fits.sbatch
# OUT overrides the root written (SMOKE=1 fixes it), and may not lie in a checkout that holds runs.
set -eo pipefail

for shared in "$WRKDIR/saasbo" "$WRKDIR/saasbo-bencher"; do
    if [ -z "${REPO:-}" ] || [ "$(readlink -f "$REPO")" = "$(readlink -f "$shared")" ]; then
        echo "set REPO to the worktree of feat/mechanism-analyses, not to a checkout that holds runs" >&2
        exit 2
    fi
done
SMOKE="${SMOKE:-0}"
retry=()
if [ "${RETRY_ERRORS:-0}" = 1 ]; then
    retry=(--retry-errors)
fi
if [ "$SMOKE" = 1 ]; then
    commit=$(git -C "$REPO" rev-parse --short HEAD)
    OUT="$REPO/runs_mech/smoke/$commit/sobol_fits"
    seeds="0"
    ns=30
else
    OUT="${OUT:-$REPO/runs_mech/sobol_fits}"
    # -m and not -f, which fails, and so passes the check, where more than the last directory is missing.
    for shared in "$WRKDIR/saasbo" "$WRKDIR/saasbo-bencher"; do
        case "$(readlink -m "$OUT")/" in
            "$(readlink -f "$shared")"/*)
                echo "OUT=$OUT lies in $shared, a checkout that holds runs" >&2
                exit 2
                ;;
        esac
    done
    seeds="0 1 2 3 4 5 6 7 8 9"
    ns=30,60,100,200
fi

# An array task gets one core: torch reads OMP_NUM_THREADS at start-up (sagp/__init__.py copies
# it into torch.set_num_threads) and XLA reads XLA_FLAGS; both must be set before Python starts.
export OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
# Without it torch 2.14 compiles a launcher with a C compiler the GPU nodes do not have.
export TORCH_DISABLE_NATIVE_JIT=1
module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

FAMILIES=(aligned3 decoupled)
CELLS=(additive-amplitude additive-lengthscale product-amplitude product-lengthscale)
i=$SLURM_ARRAY_TASK_ID
if (( i >= 8 )); then
    echo "task $i has no work: the array is 0-7" >&2
    exit 2
fi
family=${FAMILIES[i / 4]}; cell=${CELLS[i % 4]}

echo "node: $(hostname)  start: $(date -Is)  repo: $REPO at $(git -C "$REPO" rev-parse --short HEAD)"
cd "$REPO"
status=0
for seed in $seeds; do
    srun python sagp_analysis/mechanism/sobol_fits.py --out "$OUT" --family "$family" \
        --cell "$cell" --seeds "$seed" --ns "$ns" "${retry[@]}" || status=1
done
echo "end: $(date -Is)"
exit $status
