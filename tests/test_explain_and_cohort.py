"""Layer 3c tests: 22-feature permutation importance, exact additive log-odds & real cohort curves."""

from __future__ import annotations

import json
from pathlib import Path

from clinical_ai_platform.evaluation.explain import explain_discharge_live

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics.json"
LIVE = ROOT / "results" / "live_model.json"
SAMPLE = ROOT / "examples" / "sample_discharge_high_risk.json"


def test_permutation_importance_has_22_clinical_features() -> None:
    pi = json.loads(METRICS.read_text(encoding="utf-8"))["permutation_importance"]
    assert len(pi["features"]) == 22
    assert pi["features"][0]["roc_drop_mean"] > 0.01


def test_explain_discharge_exact_additive_invariant() -> None:
    live = json.loads(LIVE.read_text(encoding="utf-8"))
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    expl = explain_discharge_live(sample, live)
    recon = expl["base_log_odds"] + sum(c["contribution_log_odds"] for c in expl["contributions"])
    assert abs(recon - expl["raw_logit"]) < 1e-2
    assert expl["mondrian_zone"] in {"AUTO_LOW_RISK", "AUTO_HIGH_RISK", "HITL_CARE_REVIEW"}
    assert "NOT medical advice" in expl["disclaimer"]


def test_cohort_curves_saved() -> None:
    cs = json.loads(METRICS.read_text(encoding="utf-8"))["cohort_stats"]
    assert len(cs["inpatient_prior_curve"]) == 5
    assert len(cs["age_decile_curve"]) == 10
