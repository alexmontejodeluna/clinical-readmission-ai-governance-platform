"""Pure-NumPy Standardizer and L2-regularized IRLS Logistic Regression."""

from __future__ import annotations

from typing import Any

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


class Standardizer:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        arr = np.asarray(X, dtype=np.float64)
        self.mean_ = arr.mean(axis=0)
        std = arr.std(axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class IRLSLogisticRegression:
    """Vectorized Newton-Raphson (IRLS) L2 Logistic Regression."""

    def __init__(self, l2: float = 12.0, max_iter: int = 20, tol: float = 1e-5) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.intercept_: float = 0.0
        self.weights_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IRLSLogisticRegression":
        arr = np.asarray(X, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        n, d = arr.shape
        Xb = np.hstack([np.ones((n, 1), dtype=np.float64), arr])
        beta = np.zeros(d + 1, dtype=np.float64)
        p0 = float(np.clip(yv.mean(), 1e-4, 1.0 - 1e-4))
        beta[0] = float(np.log(p0 / (1.0 - p0)))
        reg = np.eye(d + 1, dtype=np.float64) * self.l2
        reg[0, 0] = 0.0

        for _ in range(self.max_iter):
            p = sigmoid(Xb @ beta)
            w = np.maximum(p * (1.0 - p), 1e-6)
            grad = Xb.T @ (p - yv) + reg @ beta
            H = (Xb * w[:, None]).T @ Xb + reg + np.eye(d + 1) * 1e-6
            step = np.clip(np.linalg.solve(H, grad), -2.5, 2.5)
            beta -= step
            if float(np.max(np.abs(step))) < self.tol:
                break

        self.intercept_ = float(beta[0])
        self.weights_ = beta[1:].copy()
        return self

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        return np.asarray(X, dtype=np.float64) @ self.weights_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logit(X))

    def export_params(self, feature_names: list[str], scaler: Standardizer) -> dict[str, Any]:
        assert self.weights_ is not None and scaler.mean_ is not None and scaler.std_ is not None
        return {
            "features": feature_names,
            "mean": [round(float(v), 6) for v in scaler.mean_],
            "std": [round(float(v), 6) for v in scaler.std_],
            "weights": [round(float(v), 6) for v in self.weights_],
            "intercept": round(float(self.intercept_), 6),
        }
