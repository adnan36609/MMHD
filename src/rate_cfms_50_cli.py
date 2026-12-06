import pandas as pd
from pathlib import Path

p = Path("results/cfms_human_eval_50.csv")
df = pd.read_csv(p)
cols = ["cultural_accuracy_1_5", "counterfactual_validity_1_5", "cross_modal_grounding_1_5"]
for idx, row in df.iterrows():
    if pd.notna(row[cols[0]]) and str(row[cols[0]]).strip() != "":
        continue
    print(f"\n[{idx+1}/{len(df)}] ID={row['sample_id']} | Type={row['pragmatic_type']} | Pred={row['stage12_raw_prediction']} ({row['confidence_score']})")
    print("TEXT:", row["text"])
    print("EXPL:", row["explanation"])
    print("CF  :", row["counterfactual_reasoning"])
    raw = input("Enter 3 scores (1-5) space-separated [Cultural CF Grounding] or 'q' to save & quit: ").strip()
    if raw.lower() == "q":
        break
    parts = raw.split()
    if len(parts) == 3:
        for c, v in zip(cols, parts):
            df.at[idx, c] = int(v)
        df.to_csv(p, index=False, encoding="utf-8")
print("Saved progress to", p)
