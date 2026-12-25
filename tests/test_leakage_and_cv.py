"""Layer 3a tests: realistic clinical ROC benchmark, patient-leakage audit & 5-fold Group CV."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics.json"


def _m() -> dict:
    assert METRICS.exists(), "Run clin-ai run first"
    return json.loads(METRICS.read_text(encoding="utf-8"))


def test_clean_models_exceed_lace_and_realistic_floor() -> None:
    mb = {r["model"]: r for r in _m()["models_benchmark"]}
    assert mb["clean_gbt_platt"]["roc_auc"] > 0.62
    assert mb["clean_irls_platt"]["roc_auc"] > 0.62
    assert mb["clean_gbt_platt"]["roc_auc"] > mb["lace_clinical_rule"]["roc_auc"]


def test_patient_leakage_audit_detects_repeat_patients() -> None:
    la = _m()["patient_leakage_audit"]
    assert la["leaked_test_patient_pct"] > 20.0
    assert la["leaked_test_encounters"] > 3000


def test_5fold_patient_group_cv_saved() -> None:
    cv = _m()["group_cv_5fold"]
    assert len(cv) == 3
    for r in cv:
        assert r["n_folds"] == 5
        assert len(r["fold_rocs"]) == 5
