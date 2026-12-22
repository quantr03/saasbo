#!/bin/bash
#SBATCH --job-name=mech-profile
#SBATCH --account=aalto_users
#SBATCH --partition=batch-csl,batch-skl,batch-milan
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#
# Tables of the fits on Sobol designs, part of the exploratory mechanism analyses (outside the preregistered
# SQ1 to SQ3), from what slurm/mech_sobol_fits.sbatch wrote, then the report and the figures again:
# lengthscale_vs_n, the profile* and *_sobol_fits tables, verdicts.csv, REPORT.md, summary.json and figures/ in
# $OUT. The other tables that $OUT holds stay as they are, since tier_a.py merge is not run. Submit from $REPO,
# the worktree of feat/mechanism-analyses, so that logs/ resolves, with the id of the array job:
#   cd $WRKDIR/saasbo-mechanism && mkdir -p logs
# The dependency is afterany and not afterok: a fit that raises makes its array task exit 1, and would raise
# again. The check fits_found in tables/crosschecks_sobol_fits.csv then says what is missing.
# Every table is written at the end, so a job that runs out of time leaves none.
# Chain the table jobs that write into one stamp (run_acq_tables, run_kernel_dim_figures, run_profile), never
# two at once: each rewrites the report and all figures.
# Smoke (reads runs_mech/smoke/<short commit>/sobol_fits/, so $REPO must still be at the commit of the smoke
# fits; writes out/smoke-<stamp>/):
#   sbatch --dependency=afterany:<sobol_fits id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp>,SMOKE=1 sagp_analysis/mechanism/run_profile.sbatch
# Full, into the stamp of the Tier A tables, whose fits the check of the excluded share reads:
#   sbatch --dependency=afterany:<sobol_fits id> --export=ALL,REPO=$WRKDIR/saasbo-mechanism,STAMP=<stamp> sagp_analysis/mechanism/run_profile.sbatch
# FITS and OUT override the root read and the output directory (SMOKE=1 fixes both, and OUT may not lie in a
# checkout that holds runs), and FIG_PY the interpreter of the figures, which need pandas and matplotlib.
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
SMOKE="${SMOKE:-0}"
FIG_PY="${FIG_PY:-$WRKDIR/sagp_analysis/2026-09-12-1428/venv/bin/python}"
subset=()
if [ "$SMOKE" = 1 ]; then
    commit=$(git -C "$REPO" rev-parse --short HEAD)
    FITS="$REPO/runs_mech/smoke/$commit/sobol_fits"
    OUT="$REPO/sagp_analysis/mechanism/out/smoke-$STAMP"
    subset=(--subset)
else
    FITS="${FITS:-$REPO/runs_mech/sobol_fits}"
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
python sagp_analysis/mechanism/ell_profile.py --fits "$FITS" --out "$OUT" "${subset[@]}"
python sagp_analysis/mechanism/report.py --out "$OUT" --repo "$REPO"
"$FIG_PY" sagp_analysis/mechanism/figures.py "$OUT"
echo "end: $(date -Is)"
