"""3-axis EU AI Act Annex III fairness audit, threshold mitigation & real Geriatric 70+ shift."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data.ingest import CLINICAL_FEATURE_COLS
from ..models.calibration import IsotonicPAVACalibrator, PlattCalibrator, binary_metrics
from ..models.gbt import FastBinnedGBTClassifier


def _audit_axis(
    axis_name: str,
    groups: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    threshold: float,
    min_n: int = 100,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for g in sorted(set(groups.tolist())):
        m = groups == g
        n = int(np.sum(m))
        if n == 0:
            continue
        bm = binary_metrics(y[m], p[m], threshold=threshold)
        rows.append({
            "group": str(g),
            "n": n,
            "prev_lt30_pct": round(100.0 * float(np.mean(y[m])), 2),
            "roc_auc": bm["roc_auc"],
            "tpr": bm["recall"],
            "fpr": bm["fpr"],
            "ece": bm["ece"],
        })
    valid = [r for r in rows if r["n"] >= min_n]
    d_fpr = round((max(r["fpr"] for r in valid) - min(r["fpr"] for r in valid)) * 100.0, 2) if len(valid) >= 2 else 0.0
    d_tpr = round((max(r["tpr"] for r in valid) - min(r["tpr"] for r in valid)) * 100.0, 2) if len(valid) >= 2 else 0.0
    return {
        "axis": axis_name,
        "delta_fpr_pp": d_fpr,
        "delta_tpr_pp": d_tpr,
        "verdict": "PASS" if d_fpr <= 5.0 else "REVIEW_REQUIRED",
        "groups": rows,
    }


def run_fairness_audit_and_mitigation(
    meta_cal: list[dict[str, Any]],
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    meta_test: list[dict[str, Any]],
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """3-axis Annex III audit + Equal-FPR threshold mitigation on age_bracket calibrated strictly on cal_patients."""
    axes_out = []
    for axis_name, field in [("race", "race_clean"), ("gender", "gender"), ("age_bracket", "age_bracket")]:
        g_te = np.asarray([m[field] for m in meta_test])
        axes_out.append(_audit_axis(axis_name, g_te, y_test, p_test, threshold))

    # Calibrate per-group age_bracket thresholds on cal_patients to match overall calibration FPR
    target_fpr = binary_metrics(y_cal, p_cal, threshold=threshold)["fpr"]
    g_ca_age = np.asarray([m["age_bracket"] for m in meta_cal])
    g_te_age = np.asarray([m["age_bracket"] for m in meta_test])
    mitigated_thrs: dict[str, float] = {}
    for grp in sorted(set(g_ca_age.tolist())):
        m_neg = (g_ca_age == grp) & (y_cal == 0)
        if int(np.sum(m_neg)) >= 50:
            mitigated_thrs[grp] = round(float(np.quantile(p_cal[m_neg], max(0.01, min(0.99, 1.0 - target_fpr)))), 4)
        else:
            mitigated_thrs[grp] = round(threshold, 4)

    pred_mit = np.asarray([1 if p_test[i] >= mitigated_thrs[g_te_age[i]] else 0 for i in range(len(y_test))], dtype=int)
    rows_after: list[dict[str, Any]] = []
    for grp in sorted(set(g_te_age.tolist())):
        m = g_te_age == grp
        yt = y_test[m]
        pr = pred_mit[m]
        tp = int(np.sum((yt == 1) & (pr == 1)))
        fn = int(np.sum((yt == 1) & (pr == 0)))
        fp = int(np.sum((yt == 0) & (pr == 1)))
        tn = int(np.sum((yt == 0) & (pr == 0)))
        rows_after.append({
            "group": grp,
            "threshold": mitigated_thrs[grp],
            "tpr": round(tp / max(1, tp + fn), 4),
            "fpr": round(fp / max(1, fp + tn), 4),
        })
    d_fpr_before = next(a["delta_fpr_pp"] for a in axes_out if a["axis"] == "age_bracket")
    d_fpr_after = round((max(r["fpr"] for r in rows_after) - min(r["fpr"] for r in rows_after)) * 100.0, 2)
    rec_before = binary_metrics(y_test, p_test, threshold=threshold)["recall"]
    rec_after = round(float(np.sum((y_test == 1) & (pred_mit == 1))) / max(1, int(np.sum(y_test == 1))), 4)

    return {
        "threshold": round(threshold, 4),
        "target_fpr_cal": round(target_fpr, 4),
        "axes": axes_out,
        "mitigation_age_bracket": {
            "thresholds": mitigated_thrs,
            "delta_fpr_before_pp": d_fpr_before,
            "delta_fpr_after_pp": d_fpr_after,
            "verdict_after": "PASS" if d_fpr_after <= 5.0 else "REVIEW_REQUIRED",
            "global_recall_before": rec_before,
            "global_recall_after": rec_after,
            "groups_after": rows_after,
        },
    }


def run_geriatric_shift_test(
    X: np.ndarray,
    y: np.ndarray,
    meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Real subpopulation shift: train on Age <70 patients, test on unseen Geriatric 70+ patients (patient-disjoint)."""
    drop_idx = CLINICAL_FEATURE_COLS.index("age_mid")
    keep = [j for j in range(X.shape[1]) if j != drop_idx]
    Xs = X[:, keep]

    u70_tr = np.asarray([i for i, m in enumerate(meta) if m["age_bracket"] != "70+" and m["split_group"] == "train_patients"], dtype=int)
    u70_ca = np.asarray([i for i, m in enumerate(meta) if m["age_bracket"] != "70+" and m["split_group"] == "cal_patients"], dtype=int)
    g70_ca = np.asarray([i for i, m in enumerate(meta) if m["age_bracket"] == "70+" and m["split_group"] == "cal_patients"], dtype=int)
    g70_ev = np.asarray([i for i, m in enumerate(meta) if m["age_bracket"] == "70+" and m["split_group"] != "cal_patients"], dtype=int)

    gbt = FastBinnedGBTClassifier(n_estimators=45, learning_rate=0.08, max_depth=3).fit(Xs[u70_tr], y[u70_tr])
    z_ev = gbt.predict_logit(Xs[g70_ev])
    raw_ev = gbt.predict_proba(Xs[g70_ev])

    pl_u70 = PlattCalibrator().fit(gbt.predict_logit(Xs[u70_ca]), y[u70_ca])
    pl_70 = PlattCalibrator().fit(gbt.predict_logit(Xs[g70_ca]), y[g70_ca])
    pava_70 = IsotonicPAVACalibrator().fit(gbt.predict_proba(Xs[g70_ca]), y[g70_ca])

    p_frozen = pl_u70.predict_proba(z_ev)
    p_platt = pl_70.predict_proba(z_ev)
    p_pava = pava_70.predict_proba(raw_ev)

    bm_f = binary_metrics(y[g70_ev], p_frozen, threshold=0.15)
    bm_pl = binary_metrics(y[g70_ev], p_platt, threshold=0.15)
    bm_pv = binary_metrics(y[g70_ev], p_pava, threshold=0.15)
    ece_red = round(100.0 * (bm_f["ece"] - bm_pl["ece"]) / max(1e-6, bm_f["ece"]), 1)

    return {
        "n_under70_train": int(len(u70_tr)),
        "n_geriatric_cal": int(len(g70_ca)),
        "n_geriatric_eval": int(len(g70_ev)),
        "under70_base_rate_pct": round(100.0 * float(np.mean(y[u70_tr])), 2),
        "geriatric_eval_base_rate_pct": round(100.0 * float(np.mean(y[g70_ev])), 2),
        "frozen_under70": {**bm_f, "mean_pred_pct": round(100.0 * float(np.mean(p_frozen)), 2)},
        "platt_recalibrated": {**bm_pl, "mean_pred_pct": round(100.0 * float(np.mean(p_platt)), 2)},
        "pava_recalibrated": {**bm_pv, "mean_pred_pct": round(100.0 * float(np.mean(p_pava)), 2)},
        "ece_reduction_platt_pct": ece_red,
        "note": "Zero tree retraining on Geriatric 70+; patient-disjoint recalibration only.",
    }
