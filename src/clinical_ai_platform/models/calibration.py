"""Globally convergent Platt scaling, Isotonic PAVA calibration & exact binary metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from .logistic import sigmoid


class PlattCalibrator:
    """2-parameter Newton-Raphson Platt scaling with safe intercept init & clipped steps."""

    def __init__(self, l2: float = 1e-2, max_iter: int = 35) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.a_: float = 1.0
        self.b_: float = 0.0

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        z = np.asarray(logits, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        X = np.column_stack([z, np.ones_like(z)])
        p0 = float(np.clip(yv.mean(), 1e-4, 1.0 - 1e-4))
        beta = np.array([0.0, float(np.log(p0 / (1.0 - p0)))], dtype=np.float64)
        reg = np.diag([self.l2, 0.0])
        for _ in range(self.max_iter):
            p = sigmoid(X @ beta)
            w = np.maximum(p * (1.0 - p), 1e-6)
            grad = X.T @ (p - yv) + reg @ beta
            H = (X * w[:, None]).T @ X + reg + np.eye(2) * 1e-6
            step = np.clip(np.linalg.solve(H, grad), -2.0, 2.0)
            beta -= step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        self.a_ = float(beta[0])
        self.b_ = float(beta[1])
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return sigmoid(self.a_ * np.asarray(logits, dtype=np.float64) + self.b_)


class IsotonicPAVACalibrator:
    """Non-parametric Pool Adjacent Violators Algorithm (PAVA) calibrator."""

    def __init__(self) -> None:
        self.xs_: np.ndarray | None = None
        self.ys_: np.ndarray | None = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "IsotonicPAVACalibrator":
        p = np.asarray(probs, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        order = np.argsort(p, kind="mergesort")
        ps = p[order]
        ys = yv[order]

        vals: list[float] = []
        wts: list[float] = []
        x_hi: list[float] = []
        for xi, yi in zip(ps, ys):
            vals.append(float(yi))
            wts.append(1.0)
            x_hi.append(float(xi))
            while len(vals) >= 2 and vals[-2] > vals[-1]:
                wn = wts[-2] + wts[-1]
                vn = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wn
                vals[-2] = vn
                wts[-2] = wn
                x_hi[-2] = x_hi[-1]
                vals.pop()
                wts.pop()
                x_hi.pop()

        self.xs_ = np.asarray(x_hi, dtype=np.float64)
        self.ys_ = np.clip(np.asarray(vals, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        assert self.xs_ is not None and self.ys_ is not None
        p = np.asarray(probs, dtype=np.float64)
        return np.clip(np.interp(p, self.xs_, self.ys_), 1e-5, 1.0 - 1e-5)


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ys_s = ys[order]
    n = len(ys_s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ys_s[j + 1] == ys_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((float(np.sum(ranks[yt == 1])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-ys, kind="mergesort")
    yt_s = yt[order]
    tp = np.cumsum(yt_s == 1)
    fp = np.cumsum(yt_s == 0)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def ece_score_np(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for b in range(n_bins):
        m = (yp >= edges[b]) & (yp < edges[b + 1]) if b < n_bins - 1 else (yp >= edges[b]) & (yp <= edges[b + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(yt[m])) - float(np.mean(yp[m])))
    return float(ece)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.15) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred = (yp >= threshold).astype(int)
    tp = int(np.sum((yt == 1) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    tn = int(np.sum((yt == 0) & (pred == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    brier = float(np.mean((yp - yt) ** 2))
    ll = float(-np.mean(yt * np.log(yp) + (1 - yt) * np.log(1.0 - yp)))
    return {
        "roc_auc": round(roc_auc_score_np(yt, yp), 4),
        "pr_auc": round(pr_auc_score_np(yt, yp), 4),
        "brier": round(brier, 4),
        "ece": round(ece_score_np(yt, yp), 4),
        "log_loss": round(ll, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "threshold": round(threshold, 4),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }
