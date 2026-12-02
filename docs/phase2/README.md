# MMHD Phase-II: Integrated Multimodal Conversational Humor Understanding (v0.9)

## Overview & Scope
MMHD Phase-II (v0.9) establishes the research and engineering foundation for extending the verified Phase-I scene-level humor detection baseline toward integrated multimodal conversational humor understanding. The mentor-proposed architecture remains partially implemented, with component-level status and limitations documented in this directory.

This directory (`docs/phase2/`) serves as the technical source of truth, experimental protocol, and progress ledger for Phase-II development. All Phase-II development is strictly **additive**:
- Phase-I code, models, metrics, and documentation remain intact and immutable.
- Phase-I baselines are anchored at Git tag `mmhd-phase1-baseline` (commit `1835a07`).
- All Phase-II modifications occur on branch `feature/mentor-architecture-v0.9`.

---

## Milestone 0: Baseline Hardening

Milestone 0 establishes the engineering and methodological foundation for Phase-II without introducing premature machine learning model dependencies:
1. **Preservation of Phase-I Assets:** Intact preservation of all 7,289 candidate records, 540 human annotations, trained logistic models, and verified benchmark metrics.
2. **Phase-I Artifact Manifest:** A curated inventory of 71 primary Phase-I artifacts identified during the local repository audit. This is not an exhaustive inventory of all generated media and research files ([`artifact_manifest.md`](artifact_manifest.md) and [`../../results/phase1_artifact_inventory.json`](../../results/phase1_artifact_inventory.json)).
3. **Rigorous Experimental Protocol:** Methodological rules governing source-video-grouped nested cross-validation, leakage-free probability calibration, paired cluster bootstrap hypothesis testing, and benchmark disentanglement ([`research_protocol.md`](research_protocol.md)).
4. **Implementation Status Tracker:** Explicit status tracking across the mentor's 13-component architecture ([`implementation_status.md`](implementation_status.md)).
5. **Automated Test Suite:** A zero-dependency `unittest` suite (`tests/`) containing 16 unit and reproducibility tests verifying data contracts, prediction invariants, schema integrity, and metric reproduction.
6. **Experiment Log:** A versioned chronological ledger documenting past findings and future milestones ([`experiment_log.md`](experiment_log.md)).

---

## Directory Organization

```text
MMHD/
|-- docs/
|   |-- research_results.md
|   `-- phase2/
|       |-- README.md
|       |-- SESSION_HANDOFF.md
|       |-- implementation_status.md
|       |-- research_protocol.md
|       |-- artifact_manifest.md
|       `-- experiment_log.md
|-- tests/
|   |-- __init__.py
|   |-- test_artifact_availability.py
|   |-- test_dataset_contracts.py
|   |-- test_grouping_and_folds.py
|   |-- test_metric_reproducibility.py
|   |-- test_prediction_invariants.py
|   `-- test_structured_output_schema.py
|-- results/
|   |-- phase1_artifact_inventory.json
|   `-- ... (Phase-I preserved result trees)
`-- src/
    |-- generate_artifact_inventory.py
    `-- ... (Phase-I preserved source scripts)
```

---

## Running the Automated Test Suite

The test suite relies exclusively on standard Python built-ins (`unittest`, `json`, `csv`, `re`, `pathlib`) and executes cleanly across both CPU and constrained host environments without internet access or new package installations:

```powershell
# From the repository root:
python -m unittest discover -s tests -p "test_*.py" -v
```

All 16 tests must pass before proposing or merging subsequent milestone implementations.
