"""15-endpoint FastAPI service for Clinical Readmission AI Governance (UCI #296)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from ..evaluation.clinical_roi import simulate_triage_budget_live
from ..evaluation.explain import explain_discharge_live
from ..governance.ledger import verify_chain

app = FastAPI(
    title="Clinical Readmission AI Governance API (EU AI Act Annex III)",
    version="1.0.0",
    description="Educational audit platform on 101,766 real hospital encounters (UCI #296, CC BY 4.0). NOT medical advice or a medical device.",
)


class DischargeRequest(BaseModel):
    encounter_ref: str = "ENC-HIGH-RISK-SAMPLE"
    age_mid: float = Field(75.0, ge=5, le=95)
    time_in_hospital: float = Field(7.0, ge=1, le=14)
    num_lab_procedures: float = Field(58.0, ge=0)
    num_procedures: float = Field(2.0, ge=0)
    num_medications: float = Field(22.0, ge=0)
    number_outpatient_log: float = Field(0.0, ge=0)
    number_emergency_log: float = Field(0.69, ge=0)
    number_inpatient_log: float = Field(1.39, ge=0)
    number_diagnoses: float = Field(9.0, ge=1)
    is_emergency_adm: float = Field(1.0, ge=0, le=1)
    is_urgent_adm: float = Field(0.0, ge=0, le=1)
    is_home_discharge: float = Field(0.0, ge=0, le=1)
    is_snf_rehab_discharge: float = Field(1.0, ge=0, le=1)
    a1c_tested: float = Field(0.0, ge=0, le=1)
    a1c_high: float = Field(0.0, ge=0, le=1)
    glu_high: float = Field(1.0, ge=0, le=1)
    insulin_prescribed: float = Field(1.0, ge=0, le=1)
    insulin_changed: float = Field(1.0, ge=0, le=1)
    med_changed: float = Field(1.0, ge=0, le=1)
    diabetes_med: float = Field(1.0, ge=0, le=1)
    diag_circulatory: float = Field(1.0, ge=0, le=1)
    diag_respiratory: float = Field(0.0, ge=0, le=1)


class TriageBudgetRequest(BaseModel):
    n_discharges: int = Field(1000, ge=10, le=50000)
    budget_pct: float = Field(15.0, ge=1.0, le=100.0)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_metrics() -> dict[str, Any]:
    p = _repo_root() / "results" / "metrics.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="results/metrics.json missing; run clin-ai run")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_live_model() -> dict[str, Any]:
    p = _repo_root() / "results" / "live_model.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="results/live_model.json missing; run clin-ai run")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "clinical-readmission-ai-governance-platform", "version": "1.0.0"}


@app.post("/api/v1/score")
def score(req: DischargeRequest) -> dict[str, Any]:
    expl = explain_discharge_live(req.model_dump(), _load_live_model())
    return {
        "encounter_ref": req.encounter_ref,
        "p_readmit_lt30": expl["p_readmit_lt30"],
        "mondrian_zone": expl["mondrian_zone"],
        "top_risk_drivers": expl["top_risk_drivers"],
        "disclaimer": expl["disclaimer"],
    }


@app.post("/api/v1/explain")
def explain(req: DischargeRequest) -> dict[str, Any]:
    return {"encounter_ref": req.encounter_ref, "explanation": explain_discharge_live(req.model_dump(), _load_live_model())}


@app.post("/api/v1/triage/simulate")
def triage_simulate(req: TriageBudgetRequest) -> dict[str, Any]:
    return simulate_triage_budget_live(req.n_discharges, req.budget_pct)


@app.get("/api/v1/benchmark/summary")
def benchmark_summary() -> dict[str, Any]:
    return _load_metrics()


@app.get("/api/v1/leakage/patient-audit")
def leakage_patient_audit() -> dict[str, Any]:
    m = _load_metrics()
    return {"patient_leakage_audit": m["patient_leakage_audit"], "group_cv_5fold": m["group_cv_5fold"]}


@app.get("/api/v1/conformal/summary")
def conformal_summary() -> dict[str, Any]:
    return {"conformal_sets": _load_metrics()["conformal_sets"]}


@app.get("/api/v1/roi/policies")
def roi_policies() -> dict[str, Any]:
    return _load_metrics()["clinical_roi"]


@app.get("/api/v1/fairness/audit")
def fairness_audit() -> dict[str, Any]:
    return _load_metrics()["fairness_audit"]


@app.get("/api/v1/shift/geriatric")
def shift_geriatric() -> dict[str, Any]:
    return _load_metrics()["geriatric_shift"]


@app.get("/api/v1/ledger/verify")
def ledger_verify() -> dict[str, Any]:
    return verify_chain(_repo_root() / "results" / "audit_ledger.sqlite")


@app.get("/api/v1/dossier.md")
def dossier_md() -> PlainTextResponse:
    p = _repo_root() / "results" / "clinical_governance_dossier.md"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Dossier missing")
    return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")


@app.get("/api/v1/charts/overview.png")
def chart_overview() -> FileResponse:
    return FileResponse(_repo_root() / "assets" / "clinical_leakage_and_benchmark.png", media_type="image/png")


@app.get("/api/v1/charts/fairness_roi.png")
def chart_fairness_roi() -> FileResponse:
    return FileResponse(_repo_root() / "assets" / "clinical_roi_and_fairness.png", media_type="image/png")


@app.get("/api/v1/charts/explainability.png")
def chart_explainability() -> FileResponse:
    return FileResponse(_repo_root() / "assets" / "clinical_explainability_cohort.png", media_type="image/png")
