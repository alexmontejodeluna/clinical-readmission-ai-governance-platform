"""End-to-end orchestration pipeline for Clinical Readmission AI Governance Platform."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .data.ingest import (
    CLINICAL_FEATURE_COLS,
    build_medallion_warehouse,
    load_gold_clinical,
    verify_raw_sha256,
)
from .evaluation.benchmark import (
    run_5fold_patient_group_cv,
    run_clinical_benchmark,
    run_patient_leakage_audit,
)
from .evaluation.clinical_roi import run_clinical_roi_simulation
from .evaluation.explain import compute_permutation_importance, explain_discharge_live
from .evaluation.fairness_shift import run_fairness_audit_and_mitigation, run_geriatric_shift_test
from .governance.clinical_dossier import generate_clinical_governance_dossier
from .governance.ledger import append_event, init_ledger, verify_chain
from .models.conformal import MarginalSplitConformal, MondrianSplitConformal
from .reporting.charts import (
    render_explainability_cohort_dashboard,
    render_leakage_benchmark_dashboard,
    render_roi_fairness_dashboard,
)
from .web.studio_builder import build_7tab_clinical_workbench


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_full_pipeline(root: Path | None = None) -> dict[str, Any]:
    base = root or _repo_root()
    raw_gz = base / "data" / "raw" / "uci296_diabetes_101k.csv.gz"
    wh_db = base / "results" / "warehouse.sqlite"
    ledger_db = base / "results" / "audit_ledger.sqlite"
    metrics_path = base / "results" / "metrics.json"
    live_path = base / "results" / "live_model.json"
    sample_csv = base / "results" / "holdout_scored_sample.csv"
    dossier_path = base / "results" / "clinical_governance_dossier.md"
    studio_path = base / "docs" / "index.html"

    sha = verify_raw_sha256(raw_gz)
    assertions, cohort_stats = build_medallion_warehouse(raw_gz, wh_db)
    X, y, lace, meta = load_gold_clinical(wh_db)

    models_bench, art = run_clinical_benchmark(X, y, lace, meta)
    leak_audit = run_patient_leakage_audit(X, y, meta, seed=2026)
    cv_5fold = run_5fold_patient_group_cv(X, y, lace, meta, n_folds=5)

    ca_idx = art["ca_idx"]
    te_idx = art["te_idx"]
    marg = MarginalSplitConformal(alpha=0.10).fit(art["p_gbt_ca"], y[ca_idx])
    mond = MondrianSplitConformal(alpha=0.10).fit(art["p_gbt_ca"], y[ca_idx])
    conformal_sets = [marg.evaluate(art["p_gbt_te"], y[te_idx]), mond.evaluate(art["p_gbt_te"], y[te_idx])]
    mond_zones_te = [mond.classify_zone(float(p)) for p in art["p_gbt_te"]]

    clinical_roi = run_clinical_roi_simulation(y[te_idx], art["p_lace_te"], art["p_gbt_te"], mond_zones_te)
    meta_ca = [meta[int(i)] for i in ca_idx]
    meta_te = [meta[int(i)] for i in te_idx]
    fairness = run_fairness_audit_and_mitigation(
        meta_ca, y[ca_idx], art["p_gbt_ca"], meta_te, y[te_idx], art["p_gbt_te"], threshold=art["t15_gbt"]
    )
    geriatric_shift = run_geriatric_shift_test(X, y, meta)

    gbt_clean = art["gbt_clean"]
    pl_gbt = art["platt_gbt"]
    perm_imp = compute_permutation_importance(
        lambda M: pl_gbt.predict_proba(gbt_clean.predict_logit(M)),
        X[te_idx], y[te_idx], CLINICAL_FEATURE_COLS, subsample=6000, n_repeats=5, seed=2026,
    )

    mond_irls = MondrianSplitConformal(alpha=0.10).fit(art["p_irls_ca"], y[ca_idx])
    live_model = {
        "irls": art["irls_clean"].export_params(CLINICAL_FEATURE_COLS, art["scaler_clean"]),
        "platt": {"a": round(art["platt_irls"].a_, 6), "b": round(art["platt_irls"].b_, 6)},
        "mondrian": {"q0_no_readmit": round(mond_irls.q0_, 6), "q1_readmit_lt30": round(mond_irls.q1_, 6)},
    }
    live_path.parent.mkdir(parents=True, exist_ok=True)
    live_path.write_text(json.dumps(live_model, indent=2, ensure_ascii=False), encoding="utf-8")

    # Sample high-risk real holdout discharge for exact log-odds waterfall
    hi_loc = int(np.argsort(art["p_irls_te"])[int(0.95 * len(te_idx))])
    hi_gi = int(te_idx[hi_loc])
    hi_vals = {f: float(X[hi_gi, j]) for j, f in enumerate(CLINICAL_FEATURE_COLS)}
    hi_meta = meta[hi_gi]
    hi_expl = explain_discharge_live(hi_vals, live_model)
    example_discharge = {
        "encounter_id": hi_meta["encounter_id"],
        "age_bracket": hi_meta["age_bracket"],
        "actual_readmit_lt30": int(y[hi_gi]),
        "explanation": hi_expl,
    }

    # Lean 1,000-row holdout CSV for CLI audit-csv & Studio Tab 7
    step_csv = max(1, len(te_idx) // 1000)
    picked = list(range(0, len(te_idx), step_csv))[:1000]
    sample_rows: list[dict[str, Any]] = []
    with sample_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["encounter_id", "age_bracket", "race_clean", "gender", "lace_proxy", "actual_lt30", "p_gbt_cal", "mondrian_zone"])
        for loc in picked:
            gi = int(te_idx[loc])
            m = meta[gi]
            pv = float(art["p_gbt_te"][loc])
            zn = mond_zones_te[loc]
            w.writerow([m["encounter_id"], m["age_bracket"], m["race_clean"], m["gender"], int(m["lace_proxy"]), int(y[gi]), f"{pv:.4f}", zn])
            if len(sample_rows) < 120:
                sample_rows.append({
                    "encounter_id": m["encounter_id"],
                    "age_bracket": m["age_bracket"],
                    "race_clean": m["race_clean"],
                    "gender": m["gender"],
                    "lace_proxy": int(m["lace_proxy"]),
                    "actual_lt30": int(y[gi]),
                    "p_gbt_cal": round(pv, 4),
                    "mondrian_zone": zn,
                })

    # SHA-256 tamper-evident SQLite clinical governance ledger
    init_ledger(ledger_db)
    append_event(ledger_db, "DATA_INGEST", "uci296_diabetes_101k", "PASS", {"sha256": sha, "bronze": cohort_stats["n_bronze"], "quarantine": cohort_stats["n_quarantine"], "silver": cohort_stats["n_silver"]})
    for a in assertions:
        append_event(ledger_db, "SQL_ASSERTION", a["assertion"], "PASS" if a["passed"] else "FAIL", {"observed": a["observed"]})
    for r in models_bench:
        append_event(ledger_db, "MODEL_EVAL", r["model"], r["cohort"], {"roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"], "brier": r["brier"], "ece": r["ece"]})
    for p in clinical_roi["policies"]:
        append_event(ledger_db, "ROI_POLICY", p["policy"], "EVALUATED", {"enrolled": p["enrolled"], "capture_rate_pct": p["capture_rate_pct"], "net_savings_eur": p["net_savings_eur"]})
    for c in conformal_sets:
        append_event(ledger_db, "CONFORMAL_SET", c["method"], "PASS", {"global": c["global_coverage"], "y0": c["stay_y0_coverage"], "y1": c["readmit_y1_coverage"], "hitl": c["hitl_review_rate"]})
    for ax in fairness["axes"]:
        append_event(ledger_db, "FAIRNESS_AUDIT", ax["axis"], ax["verdict"], {"delta_fpr_pp": ax["delta_fpr_pp"], "delta_tpr_pp": ax["delta_tpr_pp"]})
    append_event(ledger_db, "GERIATRIC_SHIFT", "under70_to_70plus", "EVALUATED", {"ece_frozen": geriatric_shift["frozen_under70"]["ece"], "ece_platt": geriatric_shift["platt_recalibrated"]["ece"]})
    for srow in sample_rows[:40]:
        append_event(ledger_db, "DISCHARGE_SCORE", str(srow["encounter_id"]), srow["mondrian_zone"], {"p": srow["p_gbt_cal"], "actual": srow["actual_lt30"]})
    ledger_status = verify_chain(ledger_db)

    metrics: dict[str, Any] = {
        "seed": 2026,
        "dataset_name": "Diabetes 130-US Hospitals (Strack et al., 2014, UCI #296, CC BY 4.0)",
        "dataset_sha256": sha,
        "synthetic_rows": 0,
        "n_bronze_encounters": cohort_stats["n_bronze"],
        "n_quarantine": cohort_stats["n_quarantine"],
        "n_silver_eligible": cohort_stats["n_silver"],
        "n_train": int(len(art["tr_idx"])),
        "n_cal": int(len(ca_idx)),
        "n_test": int(len(te_idx)),
        "sql_assertions": assertions,
        "cohort_stats": cohort_stats,
        "models_benchmark": models_bench,
        "calibration_comparison": art["calibration_comparison"],
        "patient_leakage_audit": leak_audit,
        "group_cv_5fold": cv_5fold,
        "conformal_sets": conformal_sets,
        "clinical_roi": clinical_roi,
        "fairness_audit": fairness,
        "geriatric_shift": geriatric_shift,
        "permutation_importance": perm_imp,
        "example_discharge_explanation": example_discharge,
        "sqlite_ledger_rows": ledger_status["rows_checked"],
        "sqlite_ledger_valid": ledger_status["valid"],
        "sqlite_ledger_head": ledger_status["head_hash"],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    dossier_md = generate_clinical_governance_dossier(metrics, ledger_status, dossier_path)
    render_leakage_benchmark_dashboard(metrics, base / "assets" / "clinical_leakage_and_benchmark.png")
    render_roi_fairness_dashboard(metrics, base / "assets" / "clinical_roi_and_fairness.png")
    render_explainability_cohort_dashboard(metrics, base / "assets" / "clinical_explainability_cohort.png")

    build_7tab_clinical_workbench(
        {"metrics": metrics, "live_model": live_model, "sample_discharges": sample_rows, "dossier_md": dossier_md},
        studio_path,
    )
    return metrics
