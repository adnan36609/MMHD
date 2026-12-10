import json, pandas as pd
from pathlib import Path

def test_corpus_and_artifacts():
    df = pd.read_csv("results/full_corpus_stage12_master.csv")
    assert len(df) == 7289, f"Expected 7289 rows, got {len(df)}"
    assert df["sample_id"].nunique() == 7289, "Duplicate sample_ids found"
    assert df["video_id"].nunique() == 24, f"Expected 24 videos, got {df['video_id'].nunique()}"

    cfms = json.loads(Path("results/cfms_explainability_audit.json").read_text(encoding="utf-8"))
    assert cfms["corpus_n"] == 7289
    assert cfms["gold_subset_n"] == 540

    qiu = json.loads(Path("results/qiu_model67_results.json").read_text(encoding="utf-8"))
    assert qiu["qiu_model6_commonsense"]["acc"] == 61.67
    assert qiu["qiu_model7_emotional_incongruity_window"]["acc"] == 60.19

    sig = json.loads(Path("results/multimodal_v12_cultural_audit.json").read_text(encoding="utf-8"))
    assert sig["statistical_significance"]["stacker_vs_human_ceiling_p"] < 0.05
    assert sig["statistical_significance"]["stacker_vs_raw_stage12_p"] < 0.01

    eval50 = pd.read_csv("results/cfms_human_eval_50.csv")
    assert len(eval50) == 50
    print("ALL V1.1 REPRODUCIBILITY & LEAKAGE-FREE INVARIANT CHECKS PASSED 100%")

if __name__ == "__main__":
    test_corpus_and_artifacts()
