#!/bin/bash
#SBATCH --job-name=bencher-refs
#SBATCH --array=0-29
#SBATCH --ntasks=1
# Four cores, 16G and 10G of node-local disk are what the earlier bencher campaign gave one run
# plus the container's nine services; the time is a guess. The smoke run (below) reads the real
# MaxRSS and elapsed time.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --tmp=10G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# The two references that need no ground truth, on the bencher tasks: one (task, reference, seed)
# per array task, 3 tasks x 2 references x 5 seeds = 30 tasks, each with a bencher container of its
# own (slurm/bencher_service.sh). No oracle_S: a real task has no true active set.
# Re-submitting the same array resumes every run in it: --time is a checkpoint interval, not a
# deadline. Submit from the repo root so logs/ resolves, or use slurm/submit_chain.sh.
# Smoke run, one dsp_map run per task (array task = 10 * task + 5 * reference + seed):
#   sbatch --export=ALL,OUT=runs_smoke/,T=22 --array=5,15,25 slurm/bencher_refs.sbatch
set -eo pipefail

REPO="${REPO:-$WRKDIR/saasbo}"
OUT="${OUT:-runs_bencher/}"
T="${T:-200}"
TASKS=(mopta08 lasso-dna rover)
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
trap stop_bencher EXIT
trap '[ -n "$pid" ] && kill "$pid" 2> /dev/null; exit 143' TERM
trap '[ -n "$pid" ] && kill "$pid" 2> /dev/null; exit 130' INT

start_bencher "${TASKS[$f]}"
python -m experiments.run_bo --family "${TASKS[$f]}" --seed "$seed" --cell "${REFS[$r]}" \
    --T "$T" --out "$OUT" &
pid=$!
wait "$pid"
