import pandas as pd, numpy as np
from pathlib import Path

p = Path("results/cfms_human_eval_50.csv")
df = pd.read_csv(p)
cols = ["cultural_accuracy_1_5", "counterfactual_validity_1_5", "cross_modal_grounding_1_5"]
scored = df.dropna(subset=cols, how="all")

if len(scored) == 0:
    print(f"READY FOR SCORING: {len(df)} stratified scenes loaded in {p}. Fill 1-5 ratings and re-run this script to generate your LaTeX table.")
else:
    means = {c: round(float(pd.to_numeric(scored[c], errors="coerce").mean()), 2) for c in cols}
    stds = {c: round(float(pd.to_numeric(scored[c], errors="coerce").std()), 2) for c in cols}
    print(f"SCORED N={len(scored)}/{len(df)} | Cultural: {means[cols[0]]}+/-{stds[cols[0]]} | CF Validity: {means[cols[1]]}+/-{stds[cols[1]]} | Grounding: {means[cols[2]]}+/-{stds[cols[2]]}")
