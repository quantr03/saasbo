#!/bin/bash
#SBATCH --job-name=narr-rerun-stage4
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053/logs/rerun-stage4-%j.out
# A rerun of the stage-4 snapshot's analyze.py (saasbo/sagp_analysis/r2d2/2026-10-02-1420, unmodified copy) on
# Triton, with the package versions its README pins (the G3 interpreter's), to regenerate the figures that the
# committed snapshot does not carry and to diff its tables against the committed ones. Output stays here.
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
R=/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053/rerun-stage4
REPO=/scratch/work/tranq8/saasbo
echo "node: $(hostname) start: $(date -Is) repo HEAD: $(git -C $REPO rev-parse --short HEAD)"
if [ ! -x "$R/venv/bin/python" ]; then
  /scratch/work/tranq8/.conda_envs/saasbo/bin/python -m venv "$R/venv"
  "$R/venv/bin/python" -m pip install --quiet --upgrade pip
  "$R/venv/bin/python" -m pip install --quiet numpy==1.26.4 scipy==1.16.3 pandas==2.3.3 matplotlib==3.10.6
fi
"$R/venv/bin/python" -m pip freeze > "$R/venv-freeze.txt"
"$R/venv/bin/python" -c "import sys, numpy, scipy, pandas, matplotlib; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__, 'matplotlib', matplotlib.__version__)"
cd "$REPO"
"$R/venv/bin/python" "$R/analyze.py" --runs runs --runs runs_r2d2 --repo "$REPO" --out "$R" --asof "" \
  --families aligned3,aligned10,anti_aligned,decoupled,interaction_g0.00,interaction_g0.25,interaction_g0.50,interaction_g0.75 \
  --seeds 0-9 --launch-commit 97eda925b
echo "analyze end: $(date -Is)"
# compare every table with the committed snapshot's: byte-identical, else numerically within 1e-9 relative
"$R/venv/bin/python" - <<'PY'
import pandas as pd, numpy as np, filecmp
from pathlib import Path
A = Path("/scratch/work/tranq8/saasbo/sagp_analysis/r2d2/2026-10-02-1420/tables")
B = Path("/scratch/work/tranq8/sagp_analysis/narrative/2026-10-05-1053/rerun-stage4/tables")
rows = []
for fa in sorted(A.glob("*.csv")):
    fb = B / fa.name
    if not fb.exists():
        rows.append((fa.name, "missing in rerun", np.nan)); continue
    if filecmp.cmp(fa, fb, shallow=False):
        rows.append((fa.name, "identical", 0.0)); continue
    a, b = pd.read_csv(fa), pd.read_csv(fb)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        rows.append((fa.name, f"shape/columns differ {a.shape} vs {b.shape}", np.nan)); continue
    worst, text = 0.0, 0
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            same_nan = np.isnan(x) == np.isnan(y)
            d = np.abs(x - y) / np.maximum(1.0, np.abs(x)); d = d[~np.isnan(d)]
            worst = max(worst, float(d.max()) if len(d) else 0.0, 0.0 if same_nan.all() else np.inf)
        else:
            text += int((a[c].astype(str) != b[c].astype(str)).sum())
    rows.append((fa.name, f"numeric max rel diff, {text} text cells differ", worst))
df = pd.DataFrame(rows, columns=["table", "result", "max_rel_diff"])
df.to_csv(B.parent / "tables_vs_committed_snapshot.csv", index=False)
print(df.to_string(index=False))
PY
echo "end: $(date -Is)"
