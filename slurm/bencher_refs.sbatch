#!/bin/bash
#SBATCH --job-name=bencher-refs
#SBATCH --array=0-29
#SBATCH --ntasks=1
# Four cores and 16G are what the earlier bencher campaign gave one run plus the container's nine
# services; the time is a guess. The smoke run (below) reads the real MaxRSS and elapsed time.
# No --tmp: the CPU partitions advertise 10 MB of node-local disk, so any request for it leaves the
# job pending with BadConstraints, although /tmp itself is there.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# The two references that need no ground truth, on the bencher tasks: one (task, reference, seed)
# per array task, 3 tasks x 2 references x 5 seeds = 30 tasks, each with a bencher container of its
# own (slurm/bencher_service.sh). No oracle_S: a real task has no true active set.
# Re-submitting the same array resumes every run in it: --time is a checkpoint interval, not a
# deadline. Submit from the repo root so logs/ resolves, or use slurm/submit_chain.sh.
# While this branch lives in a checkout of its own, add REPO=<that checkout> to --export (the
# default, $WRKDIR/saasbo, is the shared checkout, which does not have these files).
# Smoke run, one dsp_map run per task (array task = 10 * task + 5 * reference + seed):
#   sbatch --export=ALL,OUT=runs_smoke/,T=22 --array=5,15,25 slurm/bencher_refs.sbatch
set -eo pipefail

REPO="${REPO:-$WRKDIR/saasbo}"
OUT="${OUT:-runs_bencher/}"
T="${T:-200}"
# svm was added on 2026-12-25 as a fourth task: its ten runs are --array=30-39. The default array
# stays 0-29, the three tasks of the first campaign.
TASKS=(mopta08 lasso-dna rover svm)
REFS=(sobol dsp_map)

# One core for the run: torch reads OMP_NUM_THREADS at start-up and XLA reads XLA_FLAGS; both must
# be set before Python starts. The container's backends inherit them.
export OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

i=$SLURM_ARRAY_TASK_ID; seed=$(( i % 5 )); r=$(( (i / 5) % 2 )); f=$(( i / 10 ))
cd "$REPO"
mkdir -p logs
source slurm/bencher_service.sh

# The run is a background process that the script waits on, so that the SIGTERM Slurm sends at the
# time limit reaches the traps (bash does not run a trap while a foreground command is running).
pid=""
cleanup() {
    trap '' TERM INT   # a second signal must not cut the cleanup short
    stop_bencher
}
stop_run() {   # the run may already be gone; that is not an error
    if [ -n "$pid" ]; then kill "$pid" 2> /dev/null || true; fi
}
trap cleanup EXIT
trap 'stop_run; exit 143' TERM
trap 'stop_run; exit 130' INT

start_bencher "${TASKS[$f]}"
python -m experiments.run_bo --family "${TASKS[$f]}" --seed "$seed" --cell "${REFS[$r]}" \
    --T "$T" --out "$OUT" &
pid=$!
wait "$pid"
