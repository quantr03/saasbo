#!/bin/bash
#SBATCH --job-name=bencher-packed
#SBATCH --partition=gpu-h100-80g-short,gpu-a100-80g,gpu-h200-141g-short,gpu-h100-80g
#SBATCH --gpus=1
# One task: the K runs are background processes of this batch script, not srun steps, so they all
# share the task's one GPU and its cores (one core each; torch and XLA are pinned to one thread).
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
# Memory is a projection, not a measurement: a run peaked at 12.3 GB at D = 100, and Lasso-DNA is
# D = 180, so six runs of mixed tasks project to about 90 GB. 120G is what fits one GPU's share of
# an A100 node (515 GB over 4 GPUs); the seed-0 pilot sets the real number.
#SBATCH --mem=120G
# Node-local disk for the container's home and /tmp (the backends' downloads), as the earlier
# bencher campaign requested.
#SBATCH --tmp=10G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# K BO runs of the four cells on bencher tasks (mopta08, lasso-dna, rover), on one GPU at the same
# time under NVIDIA MPS. This is slurm/r2d2_packed.sbatch with three differences: the default
# account and whichever of an H100, an A100 or an H200 Slurm can start first (Quan, 2026-12-15:
# the H200 queue alone was a day and a half); one bencher container per task, shared by its K runs
# (slurm/bencher_service.sh), started before the runs and stopped on every way out; and no
# --objective-dir, since a bencher task is not a stored objective. What packing does to a run, and
# why MPS, is documented in slurm/r2d2_packed.sbatch and not repeated here.
#
# WALL TIMES: a packed run's wall times are about 1.7x an unpacked run's (measured at D = 100) and
# depend on what shares its GPU and on the GPU type, which each run's manifest records. Compare
# them within one GPU type and one K only, and never with unpacked runs' wall times. Regret-free
# readouts (best_f, the relevance summaries) do not depend on the device.
#
# Input: WORK (required), a work list file with one run per line, "<cell> <task> <seed>", e.g.
#   additive/amplitude lasso-dna 3
# Blank lines and # comments are skipped; a relative WORK is read from REPO. Array task i runs the
# list's runs K*i .. K*i+K-1 (K, default 8); a task past the end exits 2. So there is no default
# --array: the caller passes --array=0-<n> with n = ceil(runs / K) - 1. OUT (default
# runs_bencher/), T (200), NUTS (512,256,16), REPO ($WRKDIR/saasbo) and BENCHER_SIF
# (slurm/bencher_service.sh) are read from the environment.
#
# Re-submitting the same array resumes every run in it (each from its own checkpoint; a run already
# at T exits in seconds), so --time is a checkpoint interval, not a deadline. Chain it:
#   pilot (seed 0, two tasks of six):
#     bash slurm/submit_chain.sh slurm/bencher_packed.sbatch 1 \
#         --export=ALL,WORK=slurm/bencher_work/seed0.txt,K=6 --array=0-1
#   bulk (seeds 1-4, eight tasks of six, as the pilot was packed):
#     bash slurm/submit_chain.sh slurm/bencher_packed.sbatch 2 \
#         --export=ALL,WORK=slurm/bencher_work/seeds1-4.txt,K=6 --array=0-7
# A run must appear once in all the work lists live at a time: two processes on one run directory
# corrupt it. Submit from the repo root with TMPDIR unset, or use slurm/submit_chain.sh. While this
# branch lives in a checkout of its own, add REPO=<that checkout> to --export: the default,
# $WRKDIR/saasbo, is the shared checkout, which does not have these files.
# As run on 2026-12-15 from $WRKDIR/saasbo-bencher: the pilot with REPO=$WRKDIR/saasbo-bencher, and
# seeds 1-4 with that and --mem=160G (six runs of one cell peak together; the pilot's early memory
# growth projected them to 87-123 GB).
set -eo pipefail

REPO="${REPO:-$WRKDIR/saasbo}"
OUT="${OUT:-runs_bencher/}"
T="${T:-200}"
NUTS="${NUTS:-512,256,16}"    # the study's NUTSConfig, unchanged
K="${K:-8}"
WORK="${WORK:?set WORK to a work list file, one '<cell> <task> <seed>' per line}"

# One core per run, and the same for the container's backends, which inherit these.
export OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
# See slurm/r2d2_packed.sbatch: the GPU nodes have no C compiler for torch's Triton kernels.
export TORCH_DISABLE_NATIVE_JIT=1
# K JAX processes share the card: without this each would try to preallocate most of its memory.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

i=${SLURM_ARRAY_TASK_ID:?submit with --array=0-<n>; this launcher has no default array}
cd "$REPO"
mkdir -p logs
source slurm/bencher_service.sh

runs=()
n=0
while IFS= read -r line || [ -n "$line" ]; do
    n=$(( n + 1 ))
    line=${line%%#*}
    cell='' task='' seed='' extra=''
    read -r cell task seed extra <<< "$line" || true
    [ -z "$cell" ] && continue
    if [ -z "$seed" ] || [ -n "$extra" ] || ! [[ $seed =~ ^[0-9]+$ ]]; then
        echo "$WORK:$n: expected '<cell> <task> <seed>', got '$line'" >&2
        exit 1
    fi
    runs+=("$cell $task $(( 10#$seed ))")
done < "$WORK"
dups=$(printf '%s\n' "${runs[@]}" | sort | uniq -d)
if [ -n "$dups" ]; then
    echo "$WORK lists a run twice (two processes would write one run directory): $dups" >&2
    exit 1
fi

first=$(( K * i ))
if (( first >= ${#runs[@]} )); then
    echo "task $i has no work: $WORK lists ${#runs[@]} runs at K = $K per task, so the array is 0-$(( (${#runs[@]} + K - 1) / K - 1 ))" >&2
    exit 2
fi
mine=("${runs[@]:first:K}")
echo "task $i on $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-unset}: runs $first-$(( first + ${#mine[@]} - 1 )) of $WORK (${#runs[@]} runs, K = $K), $(date '+%F %T')"

if ! command -v nvidia-cuda-mps-control > /dev/null; then
    echo "no nvidia-cuda-mps-control on $(hostname): without MPS a packed run is 2.4x slower; not starting" >&2
    exit 1
fi
MPS_ROOT="${TMPDIR:-$REPO/logs}/mps_${SLURM_JOB_ID}"
export CUDA_MPS_PIPE_DIRECTORY="$MPS_ROOT/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS_ROOT/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

# The container and the daemon are stopped on every way out: normal end, a failed run, and the
# SIGTERM Slurm sends at the time limit or on scancel (the runs are sent SIGTERM too; each resumes
# from its checkpoint).
mps_up=0
pids=()
stop_mps() {
    if [ "$mps_up" = 1 ]; then
        echo quit | nvidia-cuda-mps-control || echo "MPS daemon did not acknowledge quit" >&2
        mps_up=0
    fi
    rm -rf "$CUDA_MPS_PIPE_DIRECTORY"
}
cleanup() {
    trap '' TERM INT   # a second signal must not cut the cleanup short
    stop_bencher
    stop_mps
}
on_signal() {   # stop the runs (each python is a child of its run_one subshell), then exit
    echo "signal received: stopping the ${#pids[@]} runs, $(date '+%F %T')" >&2
    if (( ${#pids[@]} )); then
        pkill -TERM -P "$(IFS=,; echo "${pids[*]}")" 2> /dev/null || true
        kill "${pids[@]}" 2> /dev/null || true
    fi
    exit "$1"
}
trap cleanup EXIT
trap 'on_signal 143' TERM
trap 'on_signal 130' INT

# The bencher tasks this slice evaluates, each made ready in turn before any run starts. Before the
# MPS daemon on purpose: the readiness probe touches no GPU, and a container that fails to start
# then ends the task before a daemon exists.
tasks=$(for run in "${mine[@]}"; do read -r _ task _ <<< "$run"; echo "$task"; done | sort -u)
# shellcheck disable=SC2086  # one word per task
start_bencher $tasks

nvidia-cuda-mps-control -d
mps_up=1
sleep 2
echo "MPS daemon started, pipe $CUDA_MPS_PIPE_DIRECTORY"

run_one() {   # cell task seed log
    local cell=$1 task=$2 seed=$3 log=$4 t0 rc=0
    t0=$(date +%s)
    python -m experiments.run_bo --family "$task" --seed "$seed" --cell "$cell" \
        --T "$T" --out "$OUT" --nuts "$NUTS" > "$log" 2>&1 || rc=$?
    echo "end   task=$task seed=$seed cell=$cell exit=$rc wall=$(( $(date +%s) - t0 ))s $(date '+%F %T')"
    return $rc
}

for run in "${mine[@]}"; do
    read -r cell task seed <<< "$run"
    log="logs/bencher-packed_${SLURM_ARRAY_JOB_ID}_${i}.${cell//\//-}.${task}.seed$(printf %02d "$seed").log"
    echo "start task=$task seed=$seed cell=$cell log=$log $(date '+%F %T')"
    run_one "$cell" "$task" "$seed" "$log" &
    pids+=($!)
done

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
pids=()
echo "task $i done: ${#mine[@]} runs, exit $status, $(date '+%F %T')"
exit $status
