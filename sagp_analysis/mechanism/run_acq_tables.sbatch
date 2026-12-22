#!/bin/bash
#SBATCH --job-name=mech-acq-tables
#SBATCH --account=aalto_users
#SBATCH --partition=batch-csl,batch-skl,batch-milan
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#
# Tier B tables of the exploratory mechanism analyses (outside the preregistered SQ1 to SQ3), from the
# records that slurm/mech_acq_replay.sbatch wrote, then the report and the figures again: the acq_*,
# crosschecks_acq and notes_acq tables, verdicts.csv, REPORT.md, summary.json and figures/ in $OUT. The
# Tier A tables that $OUT holds stay as they are, since nothing is merged. Submit from $REPO, the
# worktree of feat/mechanism-analyses, so that logs/ resolves, with the id of the replay array:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# The dependency is afterany and not afterok: a replay that fails makes its array task exit 1, and would block
# the tables. The check replays_found then says what is missing.
# Chain the table jobs that write into one stamp (run_acq_tables, run_kernel_dim_figures, run_profile), never
# two at once: each rewrites the report and all figures.
# Smoke (reads runs_mech/smoke/<short commit>/acq_replay, so $REPO must still be at the commit of the smoke
# replays; writes out/smoke-<stamp>/):
#   sbatch --dependency=afterany:<replay id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp>,SMOKE=1 sagp_analysis/mechanism/run_acq_tables.sbatch
# Full, into the stamp of the Tier A tables:
#   sbatch --dependency=afterany:<replay id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp> sagp_analysis/mechanism/run_acq_tables.sbatch
# REPLAYS, RUNS and OUT override the roots read and the directory written (SMOKE=1 fixes REPLAYS and
# OUT); the replays and the runs are only read, and OUT may not lie in a checkout that holds runs. The
# check replays_found fails if a run of the campaign lacks a replay: acq_missing.csv names them. FIG_PY overrides the interpreter of the figures, which
# need pandas and matplotlib.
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
SMOKE="${SMOKE:-0}"
FIG_PY="${FIG_PY:-$WRKDIR/sagp_analysis/2026-09-12-1428/venv/bin/python}"
SUBSET=
if [ "$SMOKE" = 1 ]; then
    SUBSET=--subset  # the smoke replays are a few of the campaign's, so their number is not judged
    commit=$(git -C "$REPO" rev-parse --short HEAD)
    REPLAYS="$REPO/runs_mech/smoke/$commit/acq_replay"
    OUT="$REPO/sagp_analysis/mechanism/out/smoke-$STAMP"
else
    REPLAYS="${REPLAYS:-$REPO/runs_mech/acq_replay}"
    OUT="${OUT:-$REPO/sagp_analysis/mechanism/out/$STAMP}"
    if [ ! -d "$OUT/tables" ]; then
        echo "$OUT holds no tables/: STAMP must name the output of the Tier A jobs" >&2
        exit 2
    fi
    for shared in "$WRKDIR/saasbo" "$WRKDIR/saasbo-bencher"; do
        case "$(readlink -f "$OUT")/" in
            "$(readlink -f "$shared")"/*)
                echo "OUT=$OUT lies in $shared, a checkout that holds runs" >&2
                exit 2
                ;;
        esac
    done
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
module load mamba
source activate saasbo        # conda's activate trips over set -u, hence set -u only afterwards
set -u

echo "node: $(hostname)  start: $(date -Is)  repo: $REPO at $(git -C "$REPO" rev-parse --short HEAD)"

cd "$REPO"
python sagp_analysis/mechanism/acq_tables.py --replays "$REPLAYS" --runs "$RUNS" --repo "$REPO" --out "$OUT" $SUBSET
python sagp_analysis/mechanism/report.py --out "$OUT" --repo "$REPO"
"$FIG_PY" sagp_analysis/mechanism/figures.py "$OUT"
echo "end: $(date -Is)"
