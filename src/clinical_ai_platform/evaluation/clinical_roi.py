"""Illustrative CMS HRRP-inspired Care-Transition Triage P&L on patient-disjoint holdout."""

from __future__ import annotations

from typing import Any

import numpy as np

READMISSION_COST_EUR = 8500.0
INTERVENTION_COST_EUR = 180.0
EXPECTED_RRR = 0.25  # 25% relative reduction in <30 readmissions for enrolled high-risk patients


def _eval_policy(
    key: str,
    label: str,
    y: np.ndarray,
    enrolled_mask: np.ndarray,
) -> dict[str, Any]:
    yt = np.asarray(y, dtype=int)
    em = np.asarray(enrolled_mask, dtype=bool)
    n_tot = len(yt)
    n_pos = int(np.sum(yt == 1))
    n_enr = int(np.sum(em))
    tp = int(np.sum((yt == 1) & em))
    prevented_exp = tp * EXPECTED_RRR
    gross_saved = prevented_exp * READMISSION_COST_EUR
    prog_cost = n_enr * INTERVENTION_COST_EUR
    net_saved = gross_saved - prog_cost
    return {
        "policy": key,
        "label_es": label,
        "enrolled": n_enr,
        "enrolled_pct": round(100.0 * n_enr / max(1, n_tot), 1),
        "readmits_captured": tp,
        "capture_rate_pct": round(100.0 * tp / max(1, n_pos), 1),
        "expected_prevented": round(prevented_exp, 1),
        "program_cost_eur": round(prog_cost, 0),
        "gross_savings_eur": round(gross_saved, 0),
        "net_savings_eur": round(net_saved, 0),
    }


def run_clinical_roi_simulation(
    y_test: np.ndarray,
    p_lace_test: np.ndarray,
    p_gbt_test: np.ndarray,
    mondrian_zones: list[str],
) -> dict[str, Any]:
    n = len(y_test)
    p_star = INTERVENTION_COST_EUR / (EXPECTED_RRR * READMISSION_COST_EUR)
    k15 = int(round(0.15 * n))
    k20 = int(round(0.20 * n))

    # 1. No intervention
    m_none = np.zeros(n, dtype=bool)

    # 2. LACE top-15% budget
    m_lace = np.zeros(n, dtype=bool)
    m_lace[np.argsort(-p_lace_test)[:k15]] = True

    # 3. Clean GBT top-15% budget
    m_ml15 = np.zeros(n, dtype=bool)
    m_ml15[np.argsort(-p_gbt_test)[:k15]] = True

    # 4. Cost-optimal unconstrained (p >= p*)
    m_opt = p_gbt_test >= p_star

    # 5. Mondrian Safe Triage (AUTO_HIGH_RISK + priority-ranked HITL up to 20% flex nurse cap)
    order = np.argsort(-p_gbt_test)
    m_mond = np.zeros(n, dtype=bool)
    cnt = 0
    for idx in order:
        if mondrian_zones[int(idx)] == "AUTO_HIGH_RISK":
            m_mond[int(idx)] = True
            cnt += 1
    for idx in order:
        if cnt >= k20:
            break
        if mondrian_zones[int(idx)] == "HITL_CARE_REVIEW" and not m_mond[int(idx)]:
            m_mond[int(idx)] = True
            cnt += 1

    policies = [
        _eval_policy("no_intervention", "Sin intervención (baseline)", y_test, m_none),
        _eval_policy("lace_top15_budget", "LACE Top-15% (cupo enfermería)", y_test, m_lace),
        _eval_policy("ml_top15_budget", "ML GBT Top-15% (mismo cupo)", y_test, m_ml15),
        _eval_policy("ml_cost_optimal_unconstrained", f"ML óptimo sin tope (p≥{p_star:.3f})", y_test, m_opt),
        _eval_policy("mondrian_safe_triage", "Mondrian HITL (cupo flex 20%)", y_test, m_mond),
    ]

    return {
        "n_holdout_discharges": n,
        "n_readmits_lt30": int(np.sum(y_test == 1)),
        "optimal_threshold_p_star": round(p_star, 4),
        "assumptions": {
            "readmission_cost_eur": READMISSION_COST_EUR,
            "intervention_cost_eur": INTERVENTION_COST_EUR,
            "expected_rrr": EXPECTED_RRR,
            "note": "Illustrative CMS HRRP-inspired transition-of-care P&L for educational comparison, not clinical guidance.",
        },
        "policies": policies,
    }


def simulate_triage_budget_live(n_discharges: int, budget_pct: float = 15.0) -> dict[str, Any]:
    n = max(10, int(n_discharges))
    cap = max(1, int(round(n * max(1.0, min(100.0, budget_pct)) / 100.0)))
    p_star = INTERVENTION_COST_EUR / (EXPECTED_RRR * READMISSION_COST_EUR)
    return {
        "n_discharges": n,
        "budget_pct": round(budget_pct, 1),
        "enrolled_slots": cap,
        "program_cost_eur": round(cap * INTERVENTION_COST_EUR, 0),
        "break_even_risk_p_star": round(p_star, 4),
        "note": "Illustrative €180 transition bundle / €8,500 readmission / 25% RRR.",
    }
