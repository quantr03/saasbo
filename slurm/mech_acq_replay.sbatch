#!/bin/bash
#SBATCH --job-name=mech-acq-replay
#SBATCH --account=aalto_users
#SBATCH --partition=batch-csl,batch-skl,batch-milan
#SBATCH --array=0-47
# One task, stated: srun would otherwise start one copy of each replay per task Slurm infers.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# Tier B of the exploratory mechanism analyses (outside the preregistered SQ1 to SQ3): re-run the
# acquisition optimizer on the draws the loop used at t = 20, 40, 100 and 199 of every stored
# synthetic run and record what it does (python -m experiments.acq_replay). Forty-eight tasks, each
# looping the seeds: family FAMILIES[i / 6], method METHODS[i % 6]. The runs are only read.
# Re-submitting the array resumes it: a t with a complete row in acq_replay.csv is skipped. A seed
# whose replay fails does not stop the task's other seeds; the task then exits 1.
#
# Submit from $REPO, the worktree of feat/mechanism-analyses, so that logs/ resolves:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# Smoke (seed 0, t = 20 and 100; writes to runs_mech/smoke/<short commit>/, the commit of $REPO when the job
# runs, so that a smoke after a change of the code replays again):
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism,SMOKE=1 --array=0 slurm/mech_acq_replay.sbatch
# Full:
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism slurm/mech_acq_replay.sbatch
# On a GPU the resources come from the command line, which overrides the header above:
#   sbatch --export=ALL,REPO=$WRKDIR/saasbo-mechanism,DEVICE=gpu --array=0-3 \
#       --partition=gpu-h200-141g-short,gpu-h200-141g-m,gpu-h100-80g,gpu-a100-80g \
#       --gpus=1 --cpus-per-task=1 --mem=32G \
#       --time=<within the partitions' limits> slurm/mech_acq_replay.sbatch
# --array=0-3 is the four cells of aligned3; without it all 48 tasks would go to GPUs. V100 nodes cannot run
# this environment's JAX (`ptxas too old`), so on gpu-debug ask for --gpus=a100:1.
# DEVICE=gpu is meant for the four cells, METHODS[0..3]. The loop built the models of dsp_map and
# oracle_S on the CPU, so a GPU replay of those draws another pool around the best points: do not
# read `reproduced` there.
# RUNS and OUT override the roots read and written (SMOKE=1 fixes OUT, and OUT may not lie in a checkout
# that holds runs), SEEDS the list of seeds; a list with spaces does not pass through --export=..., so set
# it in the environment:
#   SEEDS="0 1 2" sbatch --export=ALL,REPO=... slurm/mech_acq_replay.sbatch
set -eo pipefail

for shared in "$WRKDIR/saasbo" "$WRKDIR/saasbo-bencher"; do
    if [ -z "${REPO:-}" ] || [ "$(readlink -f "$REPO")" = "$(readlink -f "$shared")" ]; then
        echo "set REPO to the worktree of feat/mechanism-analyses, not to a checkout that holds runs" >&2
        exit 2
    fi
done
RUNS="${RUNS:-$WRKDIR/saasbo/runs}"
SMOKE="${SMOKE:-0}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
DEVICE="${DEVICE:-cpu}"

# torch reads its thread count at start-up (sagp/__init__.py copies OMP_NUM_THREADS into
# torch.set_num_threads) and XLA reads XLA_FLAGS, so all of it is set before Python starts.
case "$DEVICE" in
    cpu)
        name=acq_replay
        export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
        ;;
    gpu)
        name=acq_replay_gpu
        export OMP_NUM_THREADS=1
        export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        # Without it torch 2.14 compiles a launcher with a C compiler the GPU nodes do not have.
        export TORCH_DISABLE_NATIVE_JIT=1
        ;;
    *)
        echo "DEVICE is cpu or gpu, not $DEVICE" >&2
        exit 2
        ;;
esac
# srun does not take --cpus-per-task over from the job (Slurm 22.05 on); this hands it on.
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

ts=20,40,100,199
if [ "$SMOKE" = 1 ]; then
    commit=$(git -C "$REPO" rev-parse --short HEAD)
    OUT="$REPO/runs_mech/smoke/$commit/$name"
    SEEDS=0
    ts=20,100
else
    OUT="${OUT:-$REPO/runs_mech/$name}"
    # -m and not -f, which fails, and so passes the check, where more than the last directory is missing.
    for shared in "$WRKDIR/saasbo" "$WRKDIR/saasbo-bencher"; do
        case "$(readlink -m "$OUT")/" in
            "$(readlink -f "$shared")"/*)
                echo "OUT=$OUT lies in $shared, a checkout that holds runs" >&2
                exit 2
                ;;
        esac
    done
fi

module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

FAMILIES=(aligned3 aligned10 anti_aligned decoupled interaction_g0.00 interaction_g0.25 interaction_g0.50 interaction_g0.75)
METHODS=(additive/amplitude product/amplitude additive/lengthscale product/lengthscale dsp_map oracle_S)
i=$SLURM_ARRAY_TASK_ID
if (( i >= 48 )); then
    echo "task $i has no work: the array is 0-47" >&2
    exit 2
fi
family=${FAMILIES[i / 6]}; method=${METHODS[i % 6]}

echo "node: $(hostname)  start: $(date -Is)  repo: $REPO at $(git -C "$REPO" rev-parse --short HEAD)"
cd "$REPO"
status=0
for seed in $SEEDS; do
    srun python -m experiments.acq_replay --runs "$RUNS" --out "$OUT" --family "$family" \
        --seed "$seed" --method "$method" --t "$ts" || status=1
done
echo "end: $(date -Is)"
exit $status
