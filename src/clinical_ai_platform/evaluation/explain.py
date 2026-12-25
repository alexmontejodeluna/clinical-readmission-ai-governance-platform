"""Holdout permutation importance (22 clinical features) & exact additive log-odds attribution."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ..data.ingest import FEATURE_GROUP
from ..models.calibration import pr_auc_score_np, roc_auc_score_np

FEATURE_LABELS_ES: dict[str, str] = {
    "age_mid": "Edad media (decil)",
    "time_in_hospital": "Días de ingreso",
    "num_lab_procedures": "Pruebas de laboratorio",
    "num_procedures": "Procedimientos",
    "num_medications": "Número de fármacos",
    "number_outpatient_log": "Visitas ambulatorias prev. (log)",
    "number_emergency_log": "Urgencias previas (log)",
    "number_inpatient_log": "Ingresos previos (log)",
    "number_diagnoses": "Diagnósticos codificados",
    "is_emergency_adm": "Ingreso por urgencias",
    "is_urgent_adm": "Ingreso urgente",
    "is_home_discharge": "Alta a domicilio",
    "is_snf_rehab_discharge": "Alta a residencia/rehab",
    "a1c_tested": "HbA1c medida",
    "a1c_high": "HbA1c elevada (>7%)",
    "glu_high": "Glucemia elevada (>200)",
    "insulin_prescribed": "Insulina pautada",
    "insulin_changed": "Cambio dosis insulina",
    "med_changed": "Cambio medicación",
    "diabetes_med": "Medicación diabetes",
    "diag_circulatory": "Diag. circulatorio",
    "diag_respiratory": "Diag. respiratorio",
}


def compute_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    subsample: int = 6000,
    n_repeats: int = 5,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_test)
    if n > subsample:
        sel = rng.choice(n, size=subsample, replace=False)
        Xs = X_test[sel].copy()
        ys = y_test[sel]
    else:
        Xs = X_test.copy()
        ys = y_test

    base_p = predict_fn(Xs)
    base_roc = roc_auc_score_np(ys, base_p)
    base_pr = pr_auc_score_np(ys, base_p)
    rows: list[dict[str, Any]] = []
    X_work = Xs.copy()
    m = Xs.shape[0]
    for j, fname in enumerate(feature_names):
        orig = Xs[:, j].copy()
        d_roc = np.empty(n_repeats, dtype=np.float64)
        d_pr = np.empty(n_repeats, dtype=np.float64)
        for r in range(n_repeats):
            X_work[:, j] = orig[rng.permutation(m)]
            pr = predict_fn(X_work)
            d_roc[r] = base_roc - roc_auc_score_np(ys, pr)
            d_pr[r] = base_pr - pr_auc_score_np(ys, pr)
        X_work[:, j] = orig
        rows.append({
            "feature": fname,
            "label_es": FEATURE_LABELS_ES.get(fname, fname),
            "group": FEATURE_GROUP.get(fname, "Other"),
            "roc_drop_mean": round(float(np.mean(d_roc)), 4),
            "roc_drop_std": round(float(np.std(d_roc, ddof=1)), 4),
            "pr_drop_mean": round(float(np.mean(d_pr)), 4),
        })
    rows.sort(key=lambda d: d["roc_drop_mean"], reverse=True)
    return {"n_eval": int(m), "base_roc": round(base_roc, 4), "base_pr": round(base_pr, 4), "features": rows}


def _sigmoid_scalar(z: float) -> float:
    zc = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-zc))


def explain_discharge_live(vals: dict[str, float], live_model: dict[str, Any]) -> dict[str, Any]:
    """Exact additive log-odds attribution, Mondrian 90% clinical zone & educational discharge checklist."""
    irls = live_model["irls"]
    raw_logit = float(irls["intercept"])
    contribs: list[dict[str, Any]] = []
    for fname, mean, std, w in zip(irls["features"], irls["mean"], irls["std"], irls["weights"]):
        xv = float(vals.get(fname, mean))
        c = float(w) * ((xv - float(mean)) / float(std))
        raw_logit += c
        contribs.append({
            "feature": fname,
            "label_es": FEATURE_LABELS_ES.get(fname, fname),
            "group": FEATURE_GROUP.get(fname, "Other"),
            "value": round(xv, 3),
            "contribution_log_odds": round(c, 5),
        })

    pa = float(live_model["platt"]["a"])
    pb = float(live_model["platt"]["b"])
    p_cal = _sigmoid_scalar(pa * raw_logit + pb)

    q0 = float(live_model["mondrian"]["q0_no_readmit"])
    q1 = float(live_model["mondrian"]["q1_readmit_lt30"])
    in0 = p_cal <= q0
    in1 = (1.0 - p_cal) <= q1
    if in0 and in1:
        zone = "HITL_CARE_REVIEW"
    elif in1:
        zone = "AUTO_HIGH_RISK"
    elif in0:
        zone = "AUTO_LOW_RISK"
    else:
        zone = "HITL_CARE_REVIEW"

    # Educational discharge care checklist (NOT medical advice!)
    checklist: list[str] = []
    if float(vals.get("number_inpatient_log", 0.0)) >= 0.69:
        checklist.append("Paciente con ingresos previos recientes: valorar llamada estructurada de transición a 48–72 h.")
    if float(vals.get("a1c_tested", 0.0)) < 0.5:
        checklist.append("HbA1c no registrada en el encuentro: revisar seguimiento analítico en Atención Primaria.")
    if float(vals.get("insulin_changed", 0.0)) >= 0.5 or float(vals.get("med_changed", 0.0)) >= 0.5:
        checklist.append("Cambio de pauta terapéutica: priorizar conciliación farmacológica y educación al alta.")
    if float(vals.get("is_snf_rehab_discharge", 0.0)) >= 0.5:
        checklist.append("Alta a centro sociosanitario/rehabilitación: confirmar informe clínico compartido.")
    if not checklist:
        checklist.append("Seguir protocolo estándar de alta y cita ambulatoria habitual.")

    pos = sorted([c for c in contribs if c["contribution_log_odds"] > 0], key=lambda x: x["contribution_log_odds"], reverse=True)
    neg = sorted([c for c in contribs if c["contribution_log_odds"] < 0], key=lambda x: x["contribution_log_odds"])
    return {
        "base_log_odds": round(float(irls["intercept"]), 5),
        "raw_logit": round(raw_logit, 5),
        "p_readmit_lt30": round(p_cal, 4),
        "mondrian_zone": zone,
        "contributions": contribs,
        "top_risk_drivers": pos[:5],
        "top_protective_drivers": neg[:5],
        "educational_checklist": checklist,
        "disclaimer": "Educational decision-support simulation only — NOT medical advice or a certified medical device.",
    }
