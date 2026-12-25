"""3 publication-grade 180-dpi 4-panel dashboards (12 panels total) for Clinical Readmission AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.edgecolor": "#cbd5e1",
        "figure.facecolor": "#ffffff",
    })


def render_leakage_benchmark_dashboard(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _apply_style()

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Gobernanza Clínica EU AI Act Anexo III: 101.766 Encuentros Reales (UCI #296 · CC BY 4.0)",
        fontsize=14.4, fontweight="bold", color="#0f172a", y=0.97,
    )
    fig.text(
        0.5, 0.935,
        f"Medallion SQLite ({metrics['n_quarantine']:,} fallecidos/hospice en cuarentena · 0 solape paciente) · 0 filas sintéticas · Uso educativo",
        ha="center", fontsize=9.8, color="#475569",
    )

    # Panel A: Clinical Benchmark + 5-fold Group CV
    ax = axes[0, 0]
    mb = metrics["models_benchmark"]
    labels_a = ["LACE\nproxy", "IRLS L2\n+ Platt", "GBT d=3\n+ Platt", "GBT d=3\n+ PAVA", "GBT solo\nvisita índice"]
    vals_a = [d["roc_auc"] for d in mb]
    cols_a = ["#64748b", "#2563eb", "#059669", "#0891b2", "#d97706"]
    xa = np.arange(len(mb))
    bars = ax.bar(xa, vals_a, width=0.58, color=cols_a)
    for bar, v in zip(bars, vals_a):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=7.9)
    ax.set_ylim(0.50, 0.78)
    ax.set_ylabel("ROC-AUC (holdout disjunto por paciente)")
    ax.set_title("A. Techo clínico realista en reingreso <30 días", fontsize=10.6, fontweight="bold", pad=10)

    # Panel B: Patient-Level Leakage & Multi-Visit Prevalence Bias
    ax = axes[0, 1]
    cs = metrics["cohort_stats"]
    la = metrics["patient_leakage_audit"]
    b_labels = [
        f"Encuentros test\ncon fuga paciente\n(row-split)",
        f"Prevalencia <30\nTodos elegibles\n(n={cs['n_silver']:,})",
        f"Prevalencia <30\nSolo índice\n(n={cs['n_index_patients']:,})",
    ]
    b_vals = [la["leaked_test_patient_pct"], cs["all_encounters_rate_pct"], cs["index_only_rate_pct"]]
    b_cols = ["#dc2626", "#d97706", "#059669"]
    xb = np.arange(3)
    bb = ax.bar(xb, b_vals, width=0.52, color=b_cols)
    for bar, v in zip(bb, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, fontsize=7.9)
    ax.set_ylim(0, max(b_vals) * 1.30)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("B. Fuga por paciente repetido y sesgo de prevalencia", fontsize=10.6, fontweight="bold", pad=10)

    # Panel C: Marginal vs Mondrian 90% Coverage (minority class rescue!)
    ax = axes[1, 0]
    cfs = metrics["conformal_sets"]
    cats = ["Global", "No reingr. (y=0)", "Reingr. <30 (y=1)"]
    marg = [cfs[0]["global_coverage"] * 100, cfs[0]["stay_y0_coverage"] * 100, cfs[0]["readmit_y1_coverage"] * 100]
    mond = [cfs[1]["global_coverage"] * 100, cfs[1]["stay_y0_coverage"] * 100, cfs[1]["readmit_y1_coverage"] * 100]
    xc = np.arange(3)
    w = 0.34
    b1 = ax.bar(xc - w / 2, marg, width=w, color="#dc2626", label=f"Marginal (HITL {cfs[0]['hitl_review_rate']*100:.1f}%)")
    b2 = ax.bar(xc + w / 2, mond, width=w, color="#059669", label=f"Mondrian (HITL {cfs[1]['hitl_review_rate']*100:.1f}%)")
    ax.axhline(90.0, color="#0f172a", linestyle=":", linewidth=1.4, label="Objetivo nominal 90 %")
    for bg in (b1, b2):
        for bar in bg:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Cobertura empírica (%)")
    ax.set_title("C. Rescate conformal Mondrian de clase minoritaria (<30)", fontsize=10.4, fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True)

    # Panel D: Real Geriatric 70+ Subpopulation Shift
    ax = axes[1, 1]
    sh = metrics["geriatric_shift"]
    lbls_d = [f"Pred. media (%)\n(real {sh['geriatric_eval_base_rate_pct']:.1f}%)", "ECE × 100\n(menor mejor)", "Brier × 100\n(menor mejor)"]
    froz = [sh["frozen_under70"]["mean_pred_pct"], sh["frozen_under70"]["ece"] * 100, sh["frozen_under70"]["brier"] * 100]
    plat = [sh["platt_recalibrated"]["mean_pred_pct"], sh["platt_recalibrated"]["ece"] * 100, sh["platt_recalibrated"]["brier"] * 100]
    pava = [sh["pava_recalibrated"]["mean_pred_pct"], sh["pava_recalibrated"]["ece"] * 100, sh["pava_recalibrated"]["brier"] * 100]
    xd = np.arange(3)
    w3 = 0.25
    b1 = ax.bar(xd - w3, froz, width=w3, color="#2563eb", label="Congelado (<70)")
    b2 = ax.bar(xd, plat, width=w3, color="#059669", label="Platt (70+ cal)")
    b3 = ax.bar(xd + w3, pava, width=w3, color="#d97706", label="PAVA (70+ cal)")
    for bg in (b1, b2, b3):
        for bar in bg:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(lbls_d, fontsize=8.0)
    ax.set_ylim(0, max(max(froz), max(plat), max(pava)) * 1.32)
    ax.set_ylabel("Porcentaje (%) / Error × 100")
    ax.set_title(f"D. Deriva geriátrica <70 → 70+ (n={sh['n_geriatric_eval']:,}, ROC {sh['frozen_under70']['roc_auc']:.3f})", fontsize=10.1, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.text(
        0.5, 0.015,
        "Datos reales: UCI #296 Diabetes 130-US Hospitals (Strack et al., 2014, CC BY 4.0, 0 filas sintéticas). Uso educativo · MIT · Alejandro Montejo de Luna.",
        ha="center", fontsize=8.4, color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.975, top=0.88, bottom=0.09, wspace=0.22, hspace=0.36)
    fig.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)


def render_roi_fairness_dashboard(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _apply_style()

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Economía de Transición Clínica, Equidad Anexo III y Mitigación por Umbral (UCI #296)",
        fontsize=14.4, fontweight="bold", color="#0f172a", y=0.97,
    )
    fig.text(
        0.5, 0.935,
        "Costes ilustrativos CMS HRRP (€8.500 reingreso / €180 intervención / 25% RRR) · Auditoría sobre raza, género y edad · 0 filas sintéticas",
        ha="center", fontsize=9.8, color="#475569",
    )

    # Panel A: Budgeted Care-Transition Net Savings (k€)
    ax = axes[0, 0]
    pols = metrics["clinical_roi"]["policies"]
    labels_a = ["Sin\ninterv.", "LACE\nTop-15%", "ML GBT\nTop-15%", "ML óptimo\nsin tope", "Mondrian\nflex 20%"]
    vals_k = [p["net_savings_eur"] / 1000.0 for p in pols]
    cols_a = ["#64748b", "#d97706", "#059669", "#2563eb", "#7c3aed"]
    xa = np.arange(len(pols))
    ba = ax.bar(xa, vals_k, width=0.58, color=cols_a)
    for bar, v, p in zip(ba, vals_k, pols):
        ax.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 12.0, f"{v:+.0f}k€\n(cap {p['capture_rate_pct']:.0f}%)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=7.9)
    ax.set_ylim(0, max(vals_k) * 1.28 + 30)
    ax.set_ylabel("Ahorro neto ilustrativo (miles €)")
    ax.set_title("A. ROI de triaje con cupo enfermería (holdout real)", fontsize=10.5, fontweight="bold", pad=10)

    # Panel B: Calibration Comparison (Uncalibrated vs Platt vs PAVA)
    ax = axes[0, 1]
    cc = metrics["calibration_comparison"]
    lbls_b = ["GBT crudo", "GBT + Platt", "GBT + PAVA"]
    eces = [cc["gbt_uncalibrated"]["ece"] * 100, cc["gbt_platt"]["ece"] * 100, cc["gbt_pava"]["ece"] * 100]
    briers = [cc["gbt_uncalibrated"]["brier"] * 100, cc["gbt_platt"]["brier"] * 100, cc["gbt_pava"]["brier"] * 100]
    xb = np.arange(3)
    w = 0.34
    b1 = ax.bar(xb - w / 2, eces, width=w, color="#d97706", label="ECE × 100 (menor mejor)")
    b2 = ax.bar(xb + w / 2, briers, width=w, color="#2563eb", label="Brier × 100 (menor mejor)")
    for bg in (b1, b2):
        for bar in bg:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=8.3)
    ax.set_ylim(0, max(max(eces), max(briers)) * 1.32)
    ax.set_ylabel("Error escalado (× 100)")
    ax.set_title("B. Calibración probabilística en holdout (<30)", fontsize=10.6, fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True)

    # Panel C: 3-Axis Fairness ΔFPR & ΔTPR (pp)
    ax = axes[1, 0]
    axes_f = metrics["fairness_audit"]["axes"]
    xc = np.arange(len(axes_f))
    dfpr = [a["delta_fpr_pp"] for a in axes_f]
    dtpr = [a["delta_tpr_pp"] for a in axes_f]
    b1 = ax.bar(xc - w / 2, dfpr, width=w, color="#dc2626", label="Brecha ΔFPR (pp)")
    b2 = ax.bar(xc + w / 2, dtpr, width=w, color="#2563eb", label="Brecha ΔTPR (pp)")
    ax.axhline(5.0, color="#059669", linestyle=":", linewidth=1.5, label="Umbral clínico 5 pp")
    for bg in (b1, b2):
        for bar in bg:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([f"{a['axis']}\n({a['verdict']})" for a in axes_f], fontsize=8.2)
    ax.set_ylim(0, max(max(dfpr), max(dtpr), 6.0) * 1.35)
    ax.set_ylabel("Brecha máxima entre subgrupos (pp)")
    ax.set_title("C. Auditoría de 3 ejes Anexo III (raza, género, edad)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel D: Threshold Mitigation on age_bracket (Before vs After)
    ax = axes[1, 1]
    mit = metrics["fairness_audit"]["mitigation_age_bracket"]
    xd = np.arange(2)
    m_vals = [mit["delta_fpr_before_pp"], mit["delta_fpr_after_pp"]]
    r_vals = [mit["global_recall_before"] * 100, mit["global_recall_after"] * 100]
    b1 = ax.bar(xd - w / 2, m_vals, width=w, color="#dc2626", label="ΔFPR edad (pp)")
    b2 = ax.bar(xd + w / 2, r_vals, width=w, color="#059669", label="Recall global (%)")
    for bg in (b1, b2):
        for bar in bg:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(["Antes\n(umbral global)", f"Después\n({mit['verdict_after']})"], fontsize=8.3)
    ax.set_ylim(0, max(max(m_vals), max(r_vals)) * 1.32)
    ax.set_ylabel("Puntos porcentuales / %")
    ax.set_title("D. Mitigación Equal-FPR en edad (calibrada en cal_patients)", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True)

    fig.text(
        0.5, 0.015,
        "Datos reales: UCI #296 Diabetes 130-US Hospitals (Strack et al., 2014, CC BY 4.0, 0 filas sintéticas). Costes ilustrativos · MIT · Alejandro Montejo de Luna.",
        ha="center", fontsize=8.4, color="#475569",
    )
    fig.subplots_adjust(left=0.06, right=0.975, top=0.88, bottom=0.09, wspace=0.22, hspace=0.36)
    fig.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)


def render_explainability_cohort_dashboard(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _apply_style()

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "Explicabilidad Clínica Log-Odds, Permutación y Curvas Reales de Riesgo (UCI #296)",
        fontsize=14.4, fontweight="bold", color="#0f172a", y=0.97,
    )
    fig.text(
        0.5, 0.935,
        "22 variables estrictamente clínicas (sin raza ni género en el modelo) · Atribución exacta aditiva · Gradiente real por ingresos previos y edad",
        ha="center", fontsize=9.8, color="#475569",
    )

    grp_cols = {
        "Prior Utilization": "#dc2626",
        "Inpatient Acuity": "#2563eb",
        "Discharge & Labs": "#059669",
        "Medication Regimen": "#d97706",
        "Primary Diagnosis": "#7c3aed",
    }

    # Panel A: Top-10 Clinical Permutation Importance
    ax = axes[0, 0]
    top_f = metrics["permutation_importance"]["features"][:10][::-1]
    ya = np.arange(len(top_f))
    means_a = [d["roc_drop_mean"] for d in top_f]
    stds_a = [d["roc_drop_std"] for d in top_f]
    cols_a = [grp_cols.get(d["group"], "#64748b") for d in top_f]
    ax.barh(ya, means_a, xerr=stds_a, capsize=2.8, color=cols_a, alpha=0.92)
    max_xa = max(m + s for m, s in zip(means_a, stds_a))
    for yi, m, s in zip(ya, means_a, stds_a):
        ax.text(max(m, 0.0) + s + 0.001, yi, f"+{m:.4f}", va="center", ha="left", fontsize=7.2, fontweight="bold")
    ax.set_yticks(ya)
    ax.set_yticklabels([d["label_es"] for d in top_f], fontsize=7.7)
    ax.set_xlim(-0.003, max_xa + 0.016)
    ax.set_xlabel("Caída de ROC-AUC al permutar (holdout)")
    ax.set_title("A. Top-10 variables clínicas (permutación)", fontsize=10.6, fontweight="bold", pad=10)
    ax.legend(handles=[Patch(facecolor=c, label=k) for k, c in grp_cols.items()], loc="lower right", fontsize=6.9, frameon=True)

    # Panel B: Exact Additive Log-Odds Waterfall (sample high-risk discharge)
    ax = axes[0, 1]
    ex = metrics["example_discharge_explanation"]["explanation"]
    top_drv = sorted(ex["contributions"], key=lambda d: abs(d["contribution_log_odds"]), reverse=True)[:8][::-1]
    yb = np.arange(len(top_drv))
    vals_b = [d["contribution_log_odds"] for d in top_drv]
    cols_b = ["#dc2626" if v > 0 else "#059669" for v in vals_b]
    ax.barh(yb, vals_b, color=cols_b, alpha=0.92)
    ax.axvline(0.0, color="#0f172a", linewidth=1.1)
    span = max(abs(v) for v in vals_b) if vals_b else 1.0
    for yi, v in zip(yb, vals_b):
        off = span * 0.03
        if v >= 0:
            ax.text(v + off, yi, f"{v:+.2f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#991b1b")
        else:
            ax.text(v - off, yi, f"{v:+.2f}", va="center", ha="right", fontsize=7.4, fontweight="bold", color="#065f46")
    ax.set_yticks(yb)
    ax.set_yticklabels([d["label_es"] for d in top_drv], fontsize=7.7)
    ax.set_xlim(-span * 1.40, span * 1.40)
    ax.set_xlabel("Contribución exacta log-odds (rojo = +riesgo, verde = −riesgo)")
    ax.set_title(f"B. Alta ejemplo: p = {ex['p_readmit_lt30']*100:.1f}% ({ex['mondrian_zone']})", fontsize=10.1, fontweight="bold", pad=10)

    # Panel C: Real Readmission Rate <30 by Prior Inpatient Visits
    ax = axes[1, 0]
    ic = metrics["cohort_stats"]["inpatient_prior_curve"]
    xc = np.arange(len(ic))
    rates_c = [d["rate_pct"] for d in ic]
    bc = ax.bar(xc, rates_c, width=0.56, color="#dc2626", alpha=0.88)
    for bar, v in zip(bc, rates_c):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([f"{d['prior_inpatient']} ing.\n(n={d['n']:,})" for d in ic], fontsize=7.9)
    ax.set_ylim(0, max(rates_c) * 1.24)
    ax.set_ylabel("Tasa real de reingreso <30 días (%)")
    ax.set_title("C. Gradiente real por ingresos hospitalarios previos", fontsize=10.6, fontweight="bold", pad=10)

    # Panel D: Real Readmission Rate <30 by Age Decile
    ax = axes[1, 1]
    ac = metrics["cohort_stats"]["age_decile_curve"]
    xd = np.arange(len(ac))
    rates_d = [d["rate_pct"] for d in ac]
    ax.plot(xd, rates_d, "o-", color="#2563eb", linewidth=2.2, markersize=5.2)
    for xi, v in zip(xd, rates_d):
        ax.text(xi, v + 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e3a8a")
    ax.set_xticks(xd)
    ax.set_xticklabels([d["age_decile"] for d in ac], fontsize=7.4, rotation=20)
    ax.set_ylim(0, max(rates_d) + 3.8)
    ax.set_xlabel("Decil real de edad")
    ax.set_ylabel("Tasa real de reingreso <30 días (%)")
    ax.set_title("D. Reingreso real <30 días por decil de edad", fontsize=10.6, fontweight="bold", pad=10)

    fig.text(
        0.5, 0.015,
        "Datos reales: UCI #296 Diabetes 130-US Hospitals (Strack et al., 2014, CC BY 4.0, 0 filas sintéticas). Uso educativo · MIT · Alejandro Montejo de Luna.",
        ha="center", fontsize=8.4, color="#475569",
    )
    fig.subplots_adjust(left=0.14, right=0.975, top=0.88, bottom=0.095, wspace=0.38, hspace=0.36)
    fig.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)
