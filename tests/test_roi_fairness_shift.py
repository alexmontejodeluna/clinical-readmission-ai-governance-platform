"""Layer 3b tests: clinical ROI policies, 3-axis fairness, geriatric 70+ shift & Mondrian minority rescue."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics.json"


def _m() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))


def test_clinical_roi_ml_beats_lace_at_same_budget() -> None:
    pols = {p["policy"]: p for p in _m()["clinical_roi"]["policies"]}
    assert len(pols) == 5
    assert pols["ml_top15_budget"]["readmits_captured"] > pols["lace_top15_budget"]["readmits_captured"]


def test_3_axis_fairness_and_mitigation_saved() -> None:
    fa = _m()["fairness_audit"]
    axes = {a["axis"] for a in fa["axes"]}
    assert axes == {"race", "gender", "age_bracket"}
    assert "mitigation_age_bracket" in fa
    assert fa["mitigation_age_bracket"]["verdict_after"] in {"PASS", "REVIEW_REQUIRED"}


def test_geriatric_70plus_shift_saved() -> None:
    sh = _m()["geriatric_shift"]
    assert sh["n_geriatric_eval"] > 30000
    assert sh["frozen_under70"]["roc_auc"] > 0.60


def test_mondrian_beats_marginal_minority_by_20pp() -> None:
    cs = {c["method"]: c for c in _m()["conformal_sets"]}
    diff = (cs["mondrian_split"]["readmit_y1_coverage"] - cs["marginal_split"]["readmit_y1_coverage"]) * 100.0
    assert diff >= 20.0
