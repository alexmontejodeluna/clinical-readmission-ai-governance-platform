"""Fast histogram-binned (uint8) pure-NumPy Gradient Boosted Decision Trees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .logistic import sigmoid


@dataclass
class _BinNode:
    is_leaf: bool
    value: float = 0.0
    feature_idx: int = -1
    bin_thr: int = -1
    left: "_BinNode | None" = None
    right: "_BinNode | None" = None


class FastBinnedGBTClassifier:
    """Histogram-binned second-order Newton log-loss GBT (zero external ML libraries)."""

    def __init__(
        self,
        n_estimators: int = 45,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        lambda_l2: float = 10.0,
        min_samples_leaf: int = 80,
        n_bins: int = 12,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.lambda_l2 = lambda_l2
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.base_score_: float = 0.0
        self.edges_: list[np.ndarray] = []
        self.trees_: list[_BinNode] = []

    def _compute_edges(self, X: np.ndarray) -> list[np.ndarray]:
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        return [np.unique(np.quantile(X[:, j], qs)).astype(np.float64) for j in range(X.shape[1])]

    def _bin_matrix(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        out = np.empty((n, d), dtype=np.uint8)
        for j in range(d):
            e = self.edges_[j]
            out[:, j] = 0 if len(e) == 0 else np.searchsorted(e, X[:, j], side="right").astype(np.uint8)
        return out

    def _fit_node(self, Xb: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int) -> _BinNode:
        G_tot = float(np.sum(g[idx]))
        H_tot = float(np.sum(h[idx]))
        n_node = len(idx)
        leaf_val = -G_tot / (H_tot + self.lambda_l2)
        if depth >= self.max_depth or n_node < 2 * self.min_samples_leaf:
            return _BinNode(is_leaf=True, value=leaf_val)

        parent_score = (G_tot * G_tot) / (H_tot + self.lambda_l2)
        best_gain = 1e-6
        best_feat = -1
        best_bin = -1
        sub_g = g[idx]
        sub_h = h[idx]

        for j in range(Xb.shape[1]):
            n_splits = len(self.edges_[j])
            if n_splits == 0:
                continue
            max_b = n_splits + 1
            col = Xb[idx, j]
            N_b = np.bincount(col, minlength=max_b)
            G_b = np.bincount(col, weights=sub_g, minlength=max_b)
            H_b = np.bincount(col, weights=sub_h, minlength=max_b)

            N_l = np.cumsum(N_b[:-1])
            N_r = n_node - N_l
            valid = (N_l >= self.min_samples_leaf) & (N_r >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            G_l = np.cumsum(G_b[:-1])
            H_l = np.cumsum(H_b[:-1])
            G_r = G_tot - G_l
            H_r = H_tot - H_l
            gains = (G_l * G_l) / (H_l + self.lambda_l2) + (G_r * G_r) / (H_r + self.lambda_l2) - parent_score
            gains = np.where(valid, gains, -1.0)
            local_best = int(np.argmax(gains))
            if float(gains[local_best]) > best_gain:
                best_gain = float(gains[local_best])
                best_feat = j
                best_bin = local_best

        if best_feat == -1:
            return _BinNode(is_leaf=True, value=leaf_val)

        mask = Xb[idx, best_feat] <= best_bin
        left = self._fit_node(Xb, g, h, idx[mask], depth + 1)
        right = self._fit_node(Xb, g, h, idx[~mask], depth + 1)
        return _BinNode(is_leaf=False, feature_idx=best_feat, bin_thr=best_bin, left=left, right=right)

    def _predict_tree_binned(self, node: _BinNode, Xb: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node.is_leaf:
            out[idx] = node.value
            return
        mask = Xb[idx, node.feature_idx] <= node.bin_thr
        if np.any(mask):
            assert node.left is not None
            self._predict_tree_binned(node.left, Xb, idx[mask], out)
        if np.any(~mask):
            assert node.right is not None
            self._predict_tree_binned(node.right, Xb, idx[~mask], out)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FastBinnedGBTClassifier":
        arr = np.asarray(X, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        p0 = float(np.clip(yv.mean(), 1e-4, 1.0 - 1e-4))
        self.base_score_ = float(np.log(p0 / (1.0 - p0)))
        self.edges_ = self._compute_edges(arr)
        Xb = self._bin_matrix(arr)

        n = len(yv)
        idx_all = np.arange(n, dtype=np.int32)
        raw = np.full(n, self.base_score_, dtype=np.float64)
        buf = np.empty(n, dtype=np.float64)
        self.trees_ = []

        for _ in range(self.n_estimators):
            p = sigmoid(raw)
            g = p - yv
            h = np.maximum(p * (1.0 - p), 1e-6)
            tree = self._fit_node(Xb, g, h, idx_all, depth=0)
            self.trees_.append(tree)
            self._predict_tree_binned(tree, Xb, idx_all, buf)
            raw += self.learning_rate * buf
        return self

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        Xb = self._bin_matrix(arr)
        n = arr.shape[0]
        idx_all = np.arange(n, dtype=np.int32)
        raw = np.full(n, self.base_score_, dtype=np.float64)
        buf = np.empty(n, dtype=np.float64)
        for tree in self.trees_:
            self._predict_tree_binned(tree, Xb, idx_all, buf)
            raw += self.learning_rate * buf
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logit(X))
