#!/bin/bash
# Sourced by the bencher launchers (slurm/bencher_packed.sbatch, slurm/bencher_refs.sbatch): starts
# one bencher container for this Slurm task and stops it again.
#
#   source slurm/bencher_service.sh
#   trap stop_bencher EXIT
#   start_bencher mopta08 lasso-dna        # the tasks this job will evaluate
#
# The service is Papenmeier's gaunab/bencher image at a fixed digest, built once on a login node
# from a three-line definition file whose %startscript runs the image's entrypoint:
#   Bootstrap: docker
#   From: gaunab/bencher@sha256:843f9867895ecf3bb49607f3d5f789fe8bcb7103c51658c34c0c0791e5b2e085
#   %startscript
#       exec python3.11 /entrypoint.py
# It is a coordinator plus eight benchmark backends, each listening on a port of its own, and the
# container shares the node's network, so every Slurm task takes its own block of nine ports. The
# clients find the coordinator through BENCHER_SERVER_PORT, which start_bencher exports
# (experiments/bencher.py reads it).
#
# Run from the repo root with the saasbo environment active and requirements-bencher.txt installed
# in it (slurm/setup_triton.sh does not install it): the service's logs end up in
# logs/bencher_<job id>/, and readiness is `python -m experiments.bencher`.
#
# The apptainer calls are those of the launcher that ran the earlier bencher campaign on Triton
# ($WRKDIR/jobs/hdbo-array.sbatch, August 2026): `instance start` with a node-local home, the ports
# handed over as APPTAINERENV_ variables, XDG_RUNTIME_DIR unset, `instance stop` at the end. Two
# things differ and have not run yet. The ports are chosen here instead of reserved with
# `srun --resv-ports`, which would need the whole launcher re-executed inside one srun step; they
# are taken from 20000-29999, outside the 12000-12999 Slurm hands out to such reservations. And the
# container gets a /tmp of its own: the backends download their data into /tmp on first use, and
# two containers on one node raced there in that campaign.

BENCHER_SIF="${BENCHER_SIF:-${WRKDIR:-/scratch/work/$USER}/containers/bencher-843f9867.sif}"
BENCHER_READY_S="${BENCHER_READY_S:-300}"   # per task, first-use downloads included
BENCHER_INSTANCE=""
BENCHER_TMP=""
BENCHER_LOGDIR=""

_bencher_port_in_use() {   # port -> 0 when something on this node listens on it
    (exec 3<> "/dev/tcp/127.0.0.1/$1") 2> /dev/null
}

_bencher_running() {
    apptainer instance list "$BENCHER_INSTANCE" 2> /dev/null \
        | awk -v name="$BENCHER_INSTANCE" 'NR > 1 && $1 == name { found = 1 } END { exit !found }'
}

start_bencher() {   # task...
    local id=${SLURM_JOB_ID:-$$} base tries=0 i task deadline free rc
    local names=(SERVER LASSO NODEP MAXSAT EBO MUJOCO SVM IOH BO4MOB)

    if [ ! -f "$BENCHER_SIF" ]; then
        echo "no bencher image at $BENCHER_SIF (set BENCHER_SIF, or build it: see slurm/bencher_service.sh)" >&2
        return 1
    fi
    # Without the client every probe below would fail the same way until the deadline.
    if ! python -c 'import bencherscaffold.client'; then
        echo "the bencher client is not installed: pip install -r requirements-bencher.txt" >&2
        return 1
    fi

    # Nine consecutive ports. The block starts from the job id, so two tasks that start together
    # on one node begin on different blocks unless their ids agree modulo 1000 (the ids of one
    # array's tasks are distinct but not consecutive); the search below then moves past any block
    # that is already listening.
    base=$(( 20000 + 10 * (id % 1000) ))
    while :; do
        free=1
        for i in 0 1 2 3 4 5 6 7 8; do
            if _bencher_port_in_use $(( base + i )); then free=0; break; fi
        done
        [ "$free" = 1 ] && break
        tries=$(( tries + 1 ))
        if (( tries >= 1000 )); then
            echo "no free block of nine ports in 20000-29999 on $(hostname)" >&2
            return 1
        fi
        base=$(( 20000 + (base - 20000 + 10) % 10000 ))
    done
    export BENCHER_SERVER_PORT=$base          # for the clients, on the host
    for i in 0 1 2 3 4 5 6 7 8; do            # for the services, inside the container
        export "APPTAINERENV_BENCHER_${names[$i]}_PORT=$(( base + i ))"
    done
    export APPTAINERENV_PYTHONUNBUFFERED=1

    # Apptainer's own cache and scratch go to the work directory, not the 10 GB home. A usable
    # XDG_RUNTIME_DIR makes rootless Apptainer ask for cgroup management, which a batch job, having
    # no user D-Bus session, cannot give it.
    export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${WRKDIR:-/scratch/work/$USER}/.cache/apptainer}"
    export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${WRKDIR:-/scratch/work/$USER}/.tmp/apptainer}"
    mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
    unset XDG_RUNTIME_DIR APPTAINERENV_XDG_RUNTIME_DIR

    # Node-local home and /tmp for the container: the entrypoint writes one log pair per backend
    # into its home, and the backends' downloads go to its /tmp. The home is itself a path under
    # /tmp, which the container sees through the private /tmp, so its files land under
    # $BENCHER_TMP/tmp on the node; stop_bencher therefore collects the logs from all of
    # $BENCHER_TMP.
    mkdir -p "/tmp/$USER"
    BENCHER_TMP=$(mktemp -d "/tmp/$USER/bencher_${id}.XXXXXX")
    mkdir -p "$BENCHER_TMP/home" "$BENCHER_TMP/tmp"
    BENCHER_LOGDIR="$PWD/logs/bencher_$id"
    mkdir -p "$BENCHER_LOGDIR"
    {
        echo "node=$(hostname)"
        echo "job_id=$id"
        echo "array_job_id=${SLURM_ARRAY_JOB_ID:-}"
        echo "array_task_id=${SLURM_ARRAY_TASK_ID:-}"
        echo "image=$BENCHER_SIF"
        echo "tasks=$*"
        for i in 0 1 2 3 4 5 6 7 8; do
            echo "port_${names[$i]}=$(( base + i ))"
        done
    } > "$BENCHER_LOGDIR/startup.txt"

    apptainer instance start --bind "$BENCHER_TMP/tmp:/tmp" --home "$BENCHER_TMP/home" \
        "$BENCHER_SIF" "bencher_$id"
    BENCHER_INSTANCE="bencher_$id"
    echo "bencher instance $BENCHER_INSTANCE on $(hostname), ports $base-$(( base + 8 )), image $BENCHER_SIF, logs $BENCHER_LOGDIR"

    # One task after the other, before any run starts: the probe's first call is also what makes a
    # backend download its data, and K runs starting together would otherwise race on it. Under
    # `timeout`, because the client sets no deadline on a call: a backend that accepts the request
    # and never answers would otherwise hold the job until its time limit.
    for task in "$@"; do
        deadline=$(( SECONDS + BENCHER_READY_S ))
        until timeout "$BENCHER_READY_S" python -m experiments.bencher --task "$task"; do
            rc=$?
            if (( rc == 2 )); then   # argparse: not a task experiments/bencher.py knows
                echo "'$task' is not a bencher task of this study" >&2
                return 1
            fi
            if ! _bencher_running; then
                echo "the bencher instance exited during start-up; see $BENCHER_LOGDIR" >&2
                return 1
            fi
            if (( SECONDS >= deadline )); then
                echo "bencher task $task did not answer within $BENCHER_READY_S s; see $BENCHER_LOGDIR" >&2
                return 1
            fi
            sleep 5
        done
    done
}

stop_bencher() {
    local log
    if [ -n "$BENCHER_INSTANCE" ]; then
        # The instance's own stdout and stderr (the entrypoint's), which apptainer keeps under the
        # home directory: the only trace of a container that failed before its backends logged.
        for log in $(apptainer instance list --logs "$BENCHER_INSTANCE" 2> /dev/null \
                | awk '{ for (i = 1; i <= NF; i++) if ($i ~ /\.(out|err)$/) print $i }'); do
            cp -p -- "$log" "$BENCHER_LOGDIR/" 2> /dev/null || true
        done
        apptainer instance stop --timeout 15 "$BENCHER_INSTANCE" > /dev/null 2>&1 \
            || echo "failed to stop the apptainer instance $BENCHER_INSTANCE" >&2
        BENCHER_INSTANCE=""
    fi
    if [ -n "$BENCHER_TMP" ]; then
        find "$BENCHER_TMP" -type f \( -name '*_bencher.out' -o -name '*_bencher.err' \) \
            -exec cp -p -- {} "$BENCHER_LOGDIR/" \; 2> /dev/null || true
        rm -rf "$BENCHER_TMP" || echo "could not remove $BENCHER_TMP" >&2
        BENCHER_TMP=""
    fi
}
