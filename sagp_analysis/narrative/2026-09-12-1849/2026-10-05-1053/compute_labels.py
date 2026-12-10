"""Ground-truth labels of the 80 study objectives (8 families x 10 seeds), rebuilt with synthobj.

Read-only on the repo. Writes tables/labels_per_coordinate.csv: one row per active coordinate, in the
rank order synthobj.families.build assigns shares and lengthscales in (select_active), with the
prescribed share s, lengthscale ell, the realized slope share g (Labels.g, coordinate-indexed), the
interaction pair a coordinate belongs to, and f_star rebuilt against the run manifest's f_star.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/scratch/work/tranq8/saasbo")
sys.path.insert(0, str(REPO))
from synthobj.families import FAMILIES as SPECS, make_family, select_active, streams  # noqa: E402

OUT = Path(sys.argv[1])
FAMILIES = ["aligned3", "aligned10", "anti_aligned", "decoupled",
            "interaction_g0.00", "interaction_g0.25", "interaction_g0.50", "interaction_g0.75"]

rows = []
for fam in FAMILIES:
    for seed in range(10):
        obj = make_family(fam, seed)
        lab = obj.labels
        n_active = len(lab.S)
        ranked = [int(c) for c in select_active(100, n_active, streams(seed).select)]
        assert sorted(ranked) == sorted(int(c) for c in lab.S), (fam, seed)
        man = json.loads((REPO / "runs" / fam / "sobol" / f"seed{seed:02d}" / "manifest.json").read_text())
        assert sorted(man["objective"]["S"]) == sorted(ranked), (fam, seed)
        partner = {}
        for a, b in lab.pairs:
            partner[int(a)], partner[int(b)] = int(b), int(a)
        for rank, c in enumerate(ranked):
            rows.append(dict(family=fam, seed=f"{seed:02d}", rank=rank, coord=c, s=float(lab.s[c]),
                             ell=float(lab.ell[c]), g=float(lab.g[c]), pair_partner=partner.get(c, -1),
                             gamma=float(lab.gamma), f_star_rebuilt=float(lab.f_star),
                             f_star_manifest=float(man["objective"]["f_star"])))
        print(fam, seed, "S", ranked, "pairs", lab.pairs, "f* rebuilt - manifest",
              f"{lab.f_star - man['objective']['f_star']:.2e}", flush=True)

df = pd.DataFrame(rows)
df["f_star_abs_diff"] = (df.f_star_rebuilt - df.f_star_manifest).abs()
df.to_csv(OUT / "tables" / "labels_per_coordinate.csv", index=False)
print("rows", len(df), "| max |f* rebuilt - manifest|", df.f_star_abs_diff.max())
print(df.groupby(["family", "rank"]).agg(s=("s", "mean"), ell=("ell", "mean"), g_mean=("g", "mean"),
                                         g_min=("g", "min"), g_max=("g", "max")).round(4).to_string())
