"""Marginal vs Class-Conditional Mondrian Split Conformal prediction sets for clinical HITL."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _finite_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def _eval_sets(y_true: np.ndarray, in0: np.ndarray, in1: np.ndarray, alpha: float, name: str, q_info: dict[str, float]) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    covered = np.where(yt == 1, in1, in0)
    hitl = in0 & in1
    empty = (~in0) & (~in1)
    auto_low = in0 & (~in1)
    auto_high = (~in0) & in1
    low_prec = float(np.mean(yt[auto_low] == 0)) if np.any(auto_low) else 0.0
    high_prec = float(np.mean(yt[auto_high] == 1)) if np.any(auto_high) else 0.0
    return {
        "method": name,
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 3),
        "global_coverage": round(float(np.mean(covered)), 4),
        "stay_y0_coverage": round(float(np.mean(in0[yt == 0])) if np.any(yt == 0) else 0.0, 4),
        "readmit_y1_coverage": round(float(np.mean(in1[yt == 1])) if np.any(yt == 1) else 0.0, 4),
        "hitl_review_rate": round(float(np.mean(hitl)), 4),
        "hitl_count": int(np.sum(hitl)),
        "auto_low_count": int(np.sum(auto_low)),
        "auto_low_precision": round(low_prec, 4),
        "auto_high_count": int(np.sum(auto_high)),
        "auto_high_precision": round(high_prec, 4),
        "empty_set_count": int(np.sum(empty)),
        "quantiles": q_info,
    }


class MarginalSplitConformal:
    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_: float = 1.0

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "MarginalSplitConformal":
        p = np.asarray(p_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=int)
        scores = np.where(y == 1, 1.0 - p, p)
        self.q_ = _finite_quantile(scores, self.alpha)
        return self

    def evaluate(self, p_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        p = np.asarray(p_test, dtype=np.float64)
        in0 = p <= self.q_
        in1 = (1.0 - p) <= self.q_
        return _eval_sets(y_test, in0, in1, self.alpha, "marginal_split", {"q_global": round(self.q_, 4)})


class MondrianSplitConformal:
    """Class-conditional Mondrian conformal sets rescuing minority (<30 readmission) coverage."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q0_: float = 1.0
        self.q1_: float = 1.0

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "MondrianSplitConformal":
        p = np.asarray(p_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=int)
        self.q0_ = _finite_quantile(p[y == 0], self.alpha)
        self.q1_ = _finite_quantile(1.0 - p[y == 1], self.alpha)
        return self

    def classify_zone(self, p_readmit: float) -> str:
        in0 = p_readmit <= self.q0_
        in1 = (1.0 - p_readmit) <= self.q1_
        if in0 and in1:
            return "HITL_CARE_REVIEW"
        if in1:
            return "AUTO_HIGH_RISK"
        if in0:
            return "AUTO_LOW_RISK"
        return "HITL_CARE_REVIEW"

    def evaluate(self, p_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        p = np.asarray(p_test, dtype=np.float64)
        in0 = p <= self.q0_
        in1 = (1.0 - p) <= self.q1_
        return _eval_sets(
            y_test, in0, in1, self.alpha, "mondrian_split",
            {"q0_no_readmit": round(self.q0_, 4), "q1_readmit_lt30": round(self.q1_, 4)},
        )
