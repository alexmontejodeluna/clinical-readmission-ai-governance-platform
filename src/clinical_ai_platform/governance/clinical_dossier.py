"""Automated Spanish EU AI Act Annex III Clinical Governance Dossier generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_clinical_governance_dossier(metrics: dict[str, Any], ledger_status: dict[str, Any], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    head = str(ledger_status.get("head_hash", ""))[:24]
    la = metrics["patient_leakage_audit"]
    sh = metrics["geriatric_shift"]
    mit = metrics["fairness_audit"]["mitigation_age_bracket"]

    lines = [
        "# Dossier Técnico de Gobernanza Clínica IA · EU AI Act Anexo III (UCI #296)",
        "",
        "**Sistema:** Clinical Readmission AI Governance Platform (`clinical-readmission-ai-governance-platform`)  ",
        "**Autor / Firma técnica:** Alejandro Montejo de Luna  ",
        f"**Dataset real:** Diabetes 130-US Hospitals (Strack et al., 2014, UCI #296, CC BY 4.0) — `{metrics['n_bronze_encounters']}` encuentros reales → `{metrics['n_quarantine']}` en cuarentena + `{metrics['n_silver_eligible']}` elegibles (**0 filas sintéticas**) · SHA-256 `{metrics['dataset_sha256'][:20]}...`",
        "",
        "> **AVISO CLÍNICO:** Software exclusivamente **educativo y de auditoría de gobernanza IA**. **NO es un dispositivo médico ni consejo clínico.** Los costes de reingreso (`€8.500`), intervención (`€180`) y reducción relativa de riesgo (`25 %`) son **ilustrativos**.",
        "",
        "---",
        "",
        "## 1. Integridad Medallion SQLite (8 aserciones clínicas)",
        "",
        "| Aserción SQL | Estado | Valor observado |",
        "| --- | --- | --- |",
    ]
    for a in metrics["sql_assertions"]:
        lines.append(f"| `{a['assertion']}` | `{'PASS' if a['passed'] else 'FAIL'}` | `{a['observed']}` |")

    lines.extend([
        "",
        "## 2. Fuga de pacientes repetidos y benchmark clínico (holdout disjunto por `patient_nbr`)",
        "",
        f"- **Fuga en *row-split* ingenuo:** **`{la['leaked_test_patient_pct']:.2f}%`** de los encuentros de test compartían paciente con entrenamiento (`ROC {la['naive_row_split']['roc_auc']:.4f}` vs `{la['patient_disjoint_split']['roc_auc']:.4f}` disjunto, inflación `+{la['roc_inflation']:.4f}`).",
        "",
        "| Modelo | Cohorte | ROC-AUC | PR-AUC | Brier | ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for r in metrics["models_benchmark"]:
        lines.append(
            f"| {r['label_es']} | `{r['cohort']}` | `{r['roc_auc']:.4f}` | `{r['pr_auc']:.4f}` | `{r['brier']:.4f}` | `{r['ece']:.4f}` |"
        )

    lines.extend([
        "",
        "## 3. Cobertura Conformal 90 % (rescate de clase minoritaria `<30`)",
        "",
        "| Método | Global | No reingreso (`y=0`) | Reingreso `<30` (`y=1`) | HITL | Vacíos |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for c in metrics["conformal_sets"]:
        lines.append(
            f"| `{c['method']}` | `{c['global_coverage']*100:.1f}%` | `{c['stay_y0_coverage']*100:.1f}%` | `{c['readmit_y1_coverage']*100:.1f}%` | `{c['hitl_review_rate']*100:.1f}%` | `{c['empty_set_count']}` |"
        )

    lines.extend([
        "",
        "## 4. Triaje de transición con cupo de enfermería (costes ilustrativos)",
        "",
        "| Política | Inscritos | Captura `<30` | Coste prog. | Ahorro neto (€) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for p in metrics["clinical_roi"]["policies"]:
        lines.append(
            f"| {p['label_es']} | `{p['enrolled']}` (`{p['enrolled_pct']:.1f}%`) | `{p['capture_rate_pct']:.1f}%` | `€{p['program_cost_eur']:,.0f}` | `€{p['net_savings_eur']:+,.0f}` |"
        )

    lines.extend([
        "",
        "## 5. Auditoría de 3 ejes EU AI Act Anexo III y deriva geriátrica `70+`",
        "",
        "| Eje | `ΔFPR` (pp) | `ΔTPR` (pp) | Veredicto (`≤5 pp`) |",
        "| --- | ---: | ---: | --- |",
    ])
    for ax in metrics["fairness_audit"]["axes"]:
        lines.append(f"| `{ax['axis']}` | `{ax['delta_fpr_pp']:.2f}` | `{ax['delta_tpr_pp']:.2f}` | `{ax['verdict']}` |")

    lines.extend([
        "",
        f"- **Mitigación por umbral (`age_bracket`):** `ΔFPR {mit['delta_fpr_before_pp']:.2f} → {mit['delta_fpr_after_pp']:.2f} pp` (`{mit['verdict_after']}`), recall global `{mit['global_recall_before']*100:.1f}% → {mit['global_recall_after']*100:.1f}%`.",
        f"- **Deriva geriátrica (`<70 → 70+`, `n_eval = {sh['n_geriatric_eval']}`, real `{sh['geriatric_eval_base_rate_pct']:.1f}%`):** `Frozen ECE {sh['frozen_under70']['ece']:.4f}` → `Platt ECE {sh['platt_recalibrated']['ece']:.4f}` (`{sh['ece_reduction_platt_pct']:+.1f}%` red.) · `PAVA ECE {sh['pava_recalibrated']['ece']:.4f}`.",
        "",
        "## 6. Trazabilidad SHA-256 y limitaciones honestas",
        "",
        f"- **Ledger SQLite SHA-256:** `valid = {ledger_status.get('valid')}` · `{ledger_status.get('rows_checked')}` eventos encadenados · `head_hash = {head}...`",
        "- **Limitaciones honestas:** Datos históricos de 1999–2008 en EE. UU.; ausencia de determinantes sociales, adherencia domiciliaria y notas clínicas libres explica el techo realista de discriminación (`ROC ~0.65–0.69`).",
        "",
        "---",
        "*Generado automáticamente por `clin-ai run` · Código MIT © 2026 Alejandro Montejo de Luna · Datos UCI #296 CC BY 4.0*",
        "",
    ])
    content = "\n".join(lines)
    out_path.write_text(content, encoding="utf-8")
    return content
