#!/bin/bash
# Sourced by the bencher launchers (slurm/bencher_packed.sbatch, slurm/bencher_refs.sbatch): starts
# one bencher container for this Slurm task and stops it again.
#
#   source slurm/bencher_service.sh
#   trap stop_bencher EXIT
#   start_bencher mopta08 lasso-dna        # the tasks this job will evaluate
#
# The service is Papenmeier's gaunab/bencher image, converted once on a login node:
#   apptainer build $WRKDIR/containers/bencher-843f9867.sif \
#       docker://gaunab/bencher@sha256:843f9867895ecf3bb49607f3d5f789fe8bcb7103c51658c34c0c0791e5b2e085
# It is a coordinator plus eight benchmark backends, each listening on a port of its own, and the
# container shares the node's network, so every Slurm task takes its own block of nine ports. The
# clients find the coordinator through BENCHER_SERVER_PORT, which start_bencher exports
# (experiments/bencher.py reads it).
#
# Run from the repo root with the saasbo environment active: the service's logs go to
# logs/bencher_<job id>/, and readiness is `python -m experiments.bencher`.
#
# RECONSTRUCTED: the launcher of the earlier bencher campaign was not kept, so the apptainer line
# below is rebuilt from that campaign's logs and has not run yet. The smoke run on Triton settles
# it (--home as the log directory, the private /tmp, and stopping by SIGTERM).

BENCHER_SIF="${BENCHER_SIF:-${WRKDIR:-/scratch/work/$USER}/containers/bencher-843f9867.sif}"
BENCHER_READY_S="${BENCHER_READY_S:-300}"   # per task, first-use downloads included
BENCHER_PID=""
BENCHER_TMP=""

_bencher_port_in_use() {   # port -> 0 when something on this node listens on it
    (exec 3<> "/dev/tcp/127.0.0.1/$1") 2> /dev/null
}

start_bencher() {   # task...
    local id=${SLURM_JOB_ID:-$$} base tries=0 i name task deadline free
    local names=(SERVER LASSO NODEP MAXSAT EBO MUJOCO SVM IOH BO4MOB)

    if [ ! -f "$BENCHER_SIF" ]; then
        echo "no bencher image at $BENCHER_SIF (set BENCHER_SIF, or build it: see slurm/bencher_service.sh)" >&2
        return 1
    fi

    # Nine consecutive ports in 12000-12999. The block starts from the job id, so the tasks of one
    # array, whose ids are consecutive, start on different blocks even when they start together.
    base=$(( 12000 + 10 * (id % 100) ))
    while :; do
        free=1
        for i in 0 1 2 3 4 5 6 7 8; do
            if _bencher_port_in_use $(( base + i )); then free=0; break; fi
        done
        [ "$free" = 1 ] && break
        tries=$(( tries + 1 ))
        if (( tries >= 100 )); then
            echo "no free block of nine ports in 12000-12999 on $(hostname)" >&2
            return 1
        fi
        base=$(( 12000 + (base - 12000 + 10) % 1000 ))
    done
    for i in 0 1 2 3 4 5 6 7 8; do
        export "BENCHER_${names[$i]}_PORT=$(( base + i ))"
    done

    # A /tmp of its own: the backends download their data there on first use, and two containers
    # on one node raced on the shared /tmp in the earlier campaign. The entrypoint writes one log
    # pair per backend into $HOME, hence --home.
    BENCHER_TMP="/tmp/bencher_$id"
    local logdir="$PWD/logs/bencher_$id"
    mkdir -p "$BENCHER_TMP" "$logdir"
    {
        echo "node=$(hostname)"
        echo "job_id=$id"
        echo "array_job_id=${SLURM_ARRAY_JOB_ID:-}"
        echo "array_task_id=${SLURM_ARRAY_TASK_ID:-}"
        echo "image=$BENCHER_SIF"
        echo "tasks=$*"
        for name in "${names[@]}"; do
            local var="BENCHER_${name}_PORT"
            echo "port_$name=${!var}"
        done
    } > "$logdir/startup.txt"

    # setsid: a process group of its own, so that stop_bencher can signal the whole container.
    setsid apptainer run --home "$logdir" --bind "$BENCHER_TMP:/tmp" "$BENCHER_SIF" \
        > "$logdir/container.out" 2> "$logdir/container.err" &
    BENCHER_PID=$!
    echo "bencher container pid $BENCHER_PID on $(hostname), ports $base-$(( base + 8 )), image $BENCHER_SIF, logs $logdir"

    # One task after the other, before any run starts: the probe's first call is also what makes a
    # backend download its data, and K runs starting together would otherwise race on it.
    for task in "$@"; do
        deadline=$(( SECONDS + BENCHER_READY_S ))
        until python -m experiments.bencher --task "$task"; do
            if ! kill -0 "$BENCHER_PID" 2> /dev/null; then
                echo "the bencher container exited during start-up; see $logdir" >&2
                return 1
            fi
            if (( SECONDS >= deadline )); then
                echo "bencher task $task did not answer within $BENCHER_READY_S s; see $logdir" >&2
                return 1
            fi
            sleep 5
        done
    done
}

stop_bencher() {
    if [ -n "$BENCHER_PID" ]; then
        # SIGTERM once a second, not once: a stop that follows the start at once can arrive
        # before setsid has made the process group, and that signal reaches nothing.
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -TERM -- "-$BENCHER_PID" 2> /dev/null || true
            kill -0 "$BENCHER_PID" 2> /dev/null || break
            sleep 1
        done
        kill -KILL -- "-$BENCHER_PID" 2> /dev/null || true
        BENCHER_PID=""
    fi
    if [ -n "$BENCHER_TMP" ]; then
        rm -rf "$BENCHER_TMP"
        BENCHER_TMP=""
    fi
}
