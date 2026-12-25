"""5-model clinical benchmark, patient-level leakage audit & 5-fold patient-grouped CV."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..models.calibration import IsotonicPAVACalibrator, PlattCalibrator, binary_metrics
from ..models.gbt import FastBinnedGBTClassifier
from ..models.logistic import IRLSLogisticRegression, Standardizer


def run_clinical_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    lace: np.ndarray,
    meta: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tr_idx = np.asarray([i for i, m in enumerate(meta) if m["split_group"] == "train_patients"], dtype=int)
    ca_idx = np.asarray([i for i, m in enumerate(meta) if m["split_group"] == "cal_patients"], dtype=int)
    te_idx = np.asarray([i for i, m in enumerate(meta) if m["split_group"] == "test_patients"], dtype=int)

    # 1. Calibrated Hospital LACE-inspired baseline
    pl_lace = PlattCalibrator().fit(lace[ca_idx], y[ca_idx])
    p_lace_ca = pl_lace.predict_proba(lace[ca_idx])
    p_lace_te = pl_lace.predict_proba(lace[te_idx])
    t_lace_15 = float(np.quantile(p_lace_ca, 0.85))

    # 2. Clean IRLS L2 + Platt (patient-disjoint)
    sc = Standardizer()
    m_irls = IRLSLogisticRegression(l2=12.0).fit(sc.fit_transform(X[tr_idx]), y[tr_idx])
    pl_irls = PlattCalibrator().fit(m_irls.predict_logit(sc.transform(X[ca_idx])), y[ca_idx])
    p_irls_ca = pl_irls.predict_proba(m_irls.predict_logit(sc.transform(X[ca_idx])))
    p_irls_te = pl_irls.predict_proba(m_irls.predict_logit(sc.transform(X[te_idx])))

    # 3. Clean FastBinnedGBT d=3 + Platt (patient-disjoint)
    m_gbt = FastBinnedGBTClassifier(n_estimators=45, learning_rate=0.08, max_depth=3).fit(X[tr_idx], y[tr_idx])
    raw_gbt_ca = m_gbt.predict_proba(X[ca_idx])
    raw_gbt_te = m_gbt.predict_proba(X[te_idx])
    pl_gbt = PlattCalibrator().fit(m_gbt.predict_logit(X[ca_idx]), y[ca_idx])
    p_gbt_ca = pl_gbt.predict_proba(m_gbt.predict_logit(X[ca_idx]))
    p_gbt_te = pl_gbt.predict_proba(m_gbt.predict_logit(X[te_idx]))

    # 4. Clean FastBinnedGBT d=3 + Isotonic PAVA
    pava_gbt = IsotonicPAVACalibrator().fit(raw_gbt_ca, y[ca_idx])
    p_pava_te = pava_gbt.predict_proba(raw_gbt_te)

    # 5. Deduplicated Index-Patient Cohort Only (1st visit per patient)
    tr_i = np.asarray([i for i in tr_idx if meta[int(i)]["is_index_encounter"] == 1], dtype=int)
    ca_i = np.asarray([i for i in ca_idx if meta[int(i)]["is_index_encounter"] == 1], dtype=int)
    te_i = np.asarray([i for i in te_idx if meta[int(i)]["is_index_encounter"] == 1], dtype=int)
    m_gbt_idx = FastBinnedGBTClassifier(n_estimators=45, learning_rate=0.08, max_depth=3).fit(X[tr_i], y[tr_i])
    pl_idx = PlattCalibrator().fit(m_gbt_idx.predict_logit(X[ca_i]), y[ca_i])
    p_idx_te = pl_idx.predict_proba(m_gbt_idx.predict_logit(X[te_i]))

    t15 = float(np.quantile(p_gbt_ca, 0.85))
    rows = [
        {"model": "lace_clinical_rule", "label_es": "Regla clínica LACE (proxy)", "cohort": "all_eligible", **binary_metrics(y[te_idx], p_lace_te, threshold=t_lace_15)},
        {"model": "clean_irls_platt", "label_es": "IRLS L2 limpio + Platt", "cohort": "all_eligible", **binary_metrics(y[te_idx], p_irls_te, threshold=float(np.quantile(p_irls_ca, 0.85)))},
        {"model": "clean_gbt_platt", "label_es": "GBT limpio d=3 + Platt", "cohort": "all_eligible", **binary_metrics(y[te_idx], p_gbt_te, threshold=t15)},
        {"model": "clean_gbt_pava", "label_es": "GBT limpio d=3 + PAVA", "cohort": "all_eligible", **binary_metrics(y[te_idx], p_pava_te, threshold=t15)},
        {"model": "index_patient_gbt_platt", "label_es": "GBT solo visita índice", "cohort": "index_only", **binary_metrics(y[te_i], p_idx_te, threshold=t15)},
    ]

    artifacts = {
        "tr_idx": tr_idx,
        "ca_idx": ca_idx,
        "te_idx": te_idx,
        "scaler_clean": sc,
        "irls_clean": m_irls,
        "platt_irls": pl_irls,
        "gbt_clean": m_gbt,
        "platt_gbt": pl_gbt,
        "p_lace_ca": p_lace_ca,
        "p_lace_te": p_lace_te,
        "p_irls_ca": p_irls_ca,
        "p_irls_te": p_irls_te,
        "p_gbt_raw_te": raw_gbt_te,
        "p_gbt_ca": p_gbt_ca,
        "p_gbt_te": p_gbt_te,
        "p_pava_te": p_pava_te,
        "t15_gbt": t15,
        "calibration_comparison": {
            "gbt_uncalibrated": binary_metrics(y[te_idx], raw_gbt_te, threshold=t15),
            "gbt_platt": binary_metrics(y[te_idx], p_gbt_te, threshold=t15),
            "gbt_pava": binary_metrics(y[te_idx], p_pava_te, threshold=t15),
        },
    }
    return rows, artifacts


def run_patient_leakage_audit(
    X: np.ndarray,
    y: np.ndarray,
    meta: list[dict[str, Any]],
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare naive row-random 80/20 split (repeat patients leak!) vs strict patient-disjoint 80/20 split."""
    n = len(y)
    split = int(round(0.80 * n))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    tr_r, te_r = perm[:split], perm[split:]

    pids = np.asarray([m["patient_nbr"] for m in meta], dtype=np.int64)
    tr_pids = set(pids[tr_r].tolist())
    leaked_mask = np.asarray([pid in tr_pids for pid in pids[te_r]], dtype=bool)
    leaked_pct = 100.0 * float(np.mean(leaked_mask))

    # Strict patient-disjoint 80/20
    tr_g = np.asarray([i for i, m in enumerate(meta) if m["split_group"] != "test_patients"], dtype=int)
    te_g = np.asarray([i for i, m in enumerate(meta) if m["split_group"] == "test_patients"], dtype=int)

    mg_r = FastBinnedGBTClassifier(n_estimators=40, learning_rate=0.08, max_depth=3).fit(X[tr_r], y[tr_r])
    pr_r = mg_r.predict_proba(X[te_r])
    bm_r = binary_metrics(y[te_r], pr_r, threshold=0.15)

    mg_g = FastBinnedGBTClassifier(n_estimators=40, learning_rate=0.08, max_depth=3).fit(X[tr_g], y[tr_g])
    pr_g = mg_g.predict_proba(X[te_g])
    bm_g = binary_metrics(y[te_g], pr_g, threshold=0.15)

    return {
        "leaked_test_encounters": int(np.sum(leaked_mask)),
        "total_random_test_encounters": int(len(te_r)),
        "leaked_test_patient_pct": round(leaked_pct, 2),
        "naive_row_split": {"roc_auc": bm_r["roc_auc"], "pr_auc": bm_r["pr_auc"], "brier": bm_r["brier"]},
        "patient_disjoint_split": {"roc_auc": bm_g["roc_auc"], "pr_auc": bm_g["pr_auc"], "brier": bm_g["brier"]},
        "roc_inflation": round(bm_r["roc_auc"] - bm_g["roc_auc"], 4),
        "pr_inflation": round(bm_r["pr_auc"] - bm_g["pr_auc"], 4),
    }


def run_5fold_patient_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    lace: np.ndarray,
    meta: list[dict[str, Any]],
    n_folds: int = 5,
) -> list[dict[str, Any]]:
    folds = np.asarray([m["fold_id"] for m in meta], dtype=int)
    specs = [
        ("lace_clinical_rule", "Regla clínica LACE"),
        ("clean_irls_platt", "IRLS L2 limpio"),
        ("clean_gbt_platt", "GBT limpio d=3"),
    ]
    buckets: dict[str, dict[str, list[float]]] = {k: {"roc": [], "pr": [], "brier": []} for k, _ in specs}

    for f in range(n_folds):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]

        pl_l = PlattCalibrator().fit(lace[tr], y[tr])
        p_l = pl_l.predict_proba(lace[va])

        sc = Standardizer()
        mi = IRLSLogisticRegression(l2=12.0).fit(sc.fit_transform(X[tr]), y[tr])
        p_i = mi.predict_proba(sc.transform(X[va]))

        mg = FastBinnedGBTClassifier(n_estimators=35, learning_rate=0.09, max_depth=3).fit(X[tr], y[tr])
        p_g = mg.predict_proba(X[va])

        for key, preds in [("lace_clinical_rule", p_l), ("clean_irls_platt", p_i), ("clean_gbt_platt", p_g)]:
            bm = binary_metrics(y[va], preds, threshold=0.15)
            buckets[key]["roc"].append(bm["roc_auc"])
            buckets[key]["pr"].append(bm["pr_auc"])
            buckets[key]["brier"].append(bm["brier"])

    return [
        {
            "model": key,
            "label_es": label,
            "n_folds": n_folds,
            "roc_mean": round(float(np.mean(buckets[key]["roc"])), 4),
            "roc_std": round(float(np.std(buckets[key]["roc"], ddof=1)), 4),
            "pr_mean": round(float(np.mean(buckets[key]["pr"])), 4),
            "brier_mean": round(float(np.mean(buckets[key]["brier"])), 4),
            "fold_rocs": [round(float(v), 4) for v in buckets[key]["roc"]],
        }
        for key, label in specs
    ]
