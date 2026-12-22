"""
ml_models.py
------------
Clean, fast, 100% pure-NumPy machine-learning classifiers and evaluation helpers
for LeafGuard AI.

Why pure NumPy?
- Zero native DLL compatibility issues (works everywhere, even on Windows systems
  where Application Control policies block newly installed compiled extensions).
- Trains in seconds on CPU with full mathematical transparency — ideal for
  explaining Gini impurity, bagging, softmax cross-entropy, and macro F1
  during a college evaluation / viva.

Implemented algorithms:
1. RandomForestModel      — Bagged Gini-impurity Decision Trees with feature subsampling
2. ExtraTreesModel        — Extremely Randomized Trees with random split thresholds
3. LogisticRegressionModel— Standardized Multinomial Softmax Regression (L2 regularized)
4. SoftVotingEnsembleModel— Weighted probability ensemble of all three classifiers
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Data Preprocessing & Splitting Utilities
# ---------------------------------------------------------------------------

def _to_numpy_2d(X) -> np.ndarray:
    """Accept a pandas DataFrame or NumPy array and return float64 2D array."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split X, y into stratified train and test sets preserving class ratios."""
    rng = np.random.default_rng(random_state)
    X_arr = _to_numpy_2d(X)
    y_arr = np.asarray(y)

    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in sorted(np.unique(y_arr)):
        cls_indices = np.where(y_arr == cls)[0].copy()
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_size)))
        test_idx.extend(cls_indices[:n_test].tolist())
        train_idx.extend(cls_indices[n_test:].tolist())

    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]


def stratified_kfold_indices(
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return list of (train_indices, val_indices) for stratified k-fold CV."""
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y)
    folds: List[List[int]] = [[] for _ in range(n_splits)]

    for cls in sorted(np.unique(y_arr)):
        cls_indices = np.where(y_arr == cls)[0].copy()
        rng.shuffle(cls_indices)
        for pos, idx in enumerate(cls_indices):
            folds[pos % n_splits].append(int(idx))

    all_idx = np.arange(len(y_arr))
    splits = []
    for f in range(n_splits):
        val = np.array(folds[f], dtype=int)
        mask = np.ones(len(y_arr), dtype=bool)
        mask[val] = False
        trn = all_idx[mask]
        splits.append((trn, val))
    return splits


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

def accuracy_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> np.ndarray:
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx_map[str(t)], idx_map[str(p)]] += 1
    return cm


def classification_metrics_np(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Compute macro F1 score and per-class precision/recall/F1/support report."""
    cm = confusion_matrix_np(y_true, y_pred, labels)
    report: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    precs: List[float] = []
    recs: List[float] = []

    for i, lbl in enumerate(labels):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        report[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1-score": round(f1, 4),
            "support": support,
        }
        f1s.append(f1)
        precs.append(prec)
        recs.append(rec)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    report["macro avg"] = {
        "precision": round(float(np.mean(precs)), 4),
        "recall": round(float(np.mean(recs)), 4),
        "f1-score": round(macro_f1, 4),
        "support": int(len(y_true)),
    }
    return macro_f1, report


# ---------------------------------------------------------------------------
# Fast Vectorized Gini Decision Tree (used by RandomForest & ExtraTrees)
# ---------------------------------------------------------------------------

@dataclass
class _TreeNode:
    feature_idx: int = -1
    threshold: float = 0.0
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None
    probs: Optional[np.ndarray] = None


class _DecisionTree:
    """CART decision tree using Gini impurity with optional ExtraTrees random splits."""

    def __init__(
        self,
        max_depth: int = 12,
        min_samples_split: int = 2,
        max_features: Optional[int] = None,
        extra_random: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.extra_random = extra_random
        self.rng = rng or np.random.default_rng(42)
        self.root: Optional[_TreeNode] = None
        self.n_classes = 0
        self.feature_importances_ = np.zeros(0, dtype=np.float64)

    @staticmethod
    def _gini(counts: np.ndarray, total: float) -> float:
        if total <= 0:
            return 0.0
        p = counts / total
        return float(1.0 - np.sum(p * p))

    def _find_best_split(self, X: np.ndarray, y_int: np.ndarray) -> Tuple[int, float, float]:
        n_samples, n_features = X.shape
        parent_counts = np.bincount(y_int, minlength=self.n_classes).astype(np.float64)
        parent_gini = self._gini(parent_counts, float(n_samples))
        if parent_gini == 0.0:
            return -1, 0.0, 0.0

        k = self.max_features or max(1, int(np.sqrt(n_features)))
        feat_candidates = self.rng.choice(n_features, size=min(k, n_features), replace=False)

        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0

        for f in feat_candidates:
            vals = X[:, f]
            vmin = float(vals.min())
            vmax = float(vals.max())
            if vmax - vmin <= 1e-12:
                continue

            if self.extra_random:
                # Extra Trees picks a single random threshold uniformly in [min, max]
                thresh_list = [float(self.rng.uniform(vmin, vmax))]
            else:
                # Fast quantile thresholds (up to 16 candidate splits per feature)
                unique_vals = np.unique(vals)
                if len(unique_vals) <= 16:
                    thresh_list = ((unique_vals[:-1] + unique_vals[1:]) * 0.5).tolist()
                else:
                    qs = np.linspace(0.08, 0.92, 14)
                    thresh_list = np.unique(np.quantile(vals, qs)).tolist()

            for thr in thresh_list:
                left_mask = vals <= thr
                n_left = int(left_mask.sum())
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue
                left_counts = np.bincount(y_int[left_mask], minlength=self.n_classes).astype(np.float64)
                right_counts = parent_counts - left_counts
                g_left = self._gini(left_counts, float(n_left))
                g_right = self._gini(right_counts, float(n_right))
                weighted_gini = (n_left * g_left + n_right * g_right) / n_samples
                gain = parent_gini - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(thr)

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, y_int: np.ndarray, depth: int) -> _TreeNode:
        n_samples = len(y_int)
        counts = np.bincount(y_int, minlength=self.n_classes).astype(np.float64)
        probs = counts / max(counts.sum(), 1.0)

        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or np.count_nonzero(counts) <= 1
        ):
            return _TreeNode(probs=probs)

        feat, thr, gain = self._find_best_split(X, y_int)
        if feat == -1 or gain <= 1e-9:
            return _TreeNode(probs=probs)

        # Weighted impurity decrease contribution for feature importance
        self.feature_importances_[feat] += gain * n_samples

        left_mask = X[:, feat] <= thr
        left_node = self._build(X[left_mask], y_int[left_mask], depth + 1)
        right_node = self._build(X[~left_mask], y_int[~left_mask], depth + 1)
        return _TreeNode(feature_idx=feat, threshold=thr, left=left_node, right=right_node, probs=probs)

    def fit(self, X: np.ndarray, y_int: np.ndarray, n_classes: int) -> "_DecisionTree":
        self.n_classes = n_classes
        self.feature_importances_ = np.zeros(X.shape[1], dtype=np.float64)
        self.root = self._build(X, y_int, 0)
        return self

    def _predict_row(self, row: np.ndarray) -> np.ndarray:
        node = self.root
        while node is not None and node.left is not None and node.right is not None:
            if row[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.probs if node is not None and node.probs is not None else np.ones(self.n_classes) / self.n_classes

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], self.n_classes), dtype=np.float64)
        for i in range(X.shape[0]):
            out[i] = self._predict_row(X[i])
        return out


# ---------------------------------------------------------------------------
# Public Ensemble & Linear Classifiers (scikit-learn-like API)
# ---------------------------------------------------------------------------

class RandomForestModel:
    """Bagged ensemble of Gini-impurity Decision Trees."""

    def __init__(
        self,
        n_estimators: int = 90,
        max_depth: int = 12,
        min_samples_split: int = 2,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees_: List[_DecisionTree] = []
        self.classes_: np.ndarray = np.array([])
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X, y) -> "RandomForestModel":
        X_arr = _to_numpy_2d(X)
        y_arr = np.asarray(y)
        self.classes_ = np.sort(np.unique(y_arr))
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_int = np.array([cls_to_idx[c] for c in y_arr], dtype=int)
        n_samples, n_features = X_arr.shape
        n_classes = len(self.classes_)
        max_feat = max(2, int(np.sqrt(n_features)))

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        total_imp = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree_rng = np.random.default_rng(int(rng.integers(0, 10**9)))
            tree = _DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feat,
                extra_random=False,
                rng=tree_rng,
            ).fit(X_arr[boot_idx], y_int[boot_idx], n_classes)
            self.trees_.append(tree)
            total_imp += tree.feature_importances_

        imp_sum = total_imp.sum()
        self.feature_importances_ = (total_imp / imp_sum) if imp_sum > 0 else np.ones(n_features) / n_features
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = _to_numpy_2d(X)
        acc = np.zeros((X_arr.shape[0], len(self.classes_)), dtype=np.float64)
        for tree in self.trees_:
            acc += tree.predict_proba(X_arr)
        return acc / max(len(self.trees_), 1)

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class ExtraTreesModel:
    """Extremely Randomized Trees ensemble (no bootstrap, random split thresholds)."""

    def __init__(
        self,
        n_estimators: int = 110,
        max_depth: int = 14,
        min_samples_split: int = 2,
        random_state: int = 123,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees_: List[_DecisionTree] = []
        self.classes_: np.ndarray = np.array([])
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X, y) -> "ExtraTreesModel":
        X_arr = _to_numpy_2d(X)
        y_arr = np.asarray(y)
        self.classes_ = np.sort(np.unique(y_arr))
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_int = np.array([cls_to_idx[c] for c in y_arr], dtype=int)
        n_features = X_arr.shape[1]
        n_classes = len(self.classes_)
        max_feat = max(3, int(np.sqrt(n_features) * 1.4))

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        total_imp = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.n_estimators):
            tree_rng = np.random.default_rng(int(rng.integers(0, 10**9)))
            tree = _DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feat,
                extra_random=True,
                rng=tree_rng,
            ).fit(X_arr, y_int, n_classes)
            self.trees_.append(tree)
            total_imp += tree.feature_importances_

        imp_sum = total_imp.sum()
        self.feature_importances_ = (total_imp / imp_sum) if imp_sum > 0 else np.ones(n_features) / n_features
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = _to_numpy_2d(X)
        acc = np.zeros((X_arr.shape[0], len(self.classes_)), dtype=np.float64)
        for tree in self.trees_:
            acc += tree.predict_proba(X_arr)
        return acc / max(len(self.trees_), 1)

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class SoftmaxRegressionModel:
    """Standardized Multinomial Logistic Regression with L2 regularization."""

    def __init__(self, lr: float = 0.25, epochs: int = 500, reg: float = 0.015):
        self.lr = lr
        self.epochs = epochs
        self.reg = reg
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])
        self.W_: np.ndarray = np.array([])
        self.b_: np.ndarray = np.array([])
        self.classes_: np.ndarray = np.array([])

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z_shift)
        return e / np.sum(e, axis=1, keepdims=True)

    def fit(self, X, y) -> "SoftmaxRegressionModel":
        X_arr = _to_numpy_2d(X)
        y_arr = np.asarray(y)
        self.classes_ = np.sort(np.unique(y_arr))
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_int = np.array([cls_to_idx[c] for c in y_arr], dtype=int)

        n_samples, n_features = X_arr.shape
        n_classes = len(self.classes_)

        self.mean_ = X_arr.mean(axis=0)
        self.std_ = np.where(X_arr.std(axis=0) > 1e-8, X_arr.std(axis=0), 1.0)
        Xs = (X_arr - self.mean_) / self.std_

        Y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        Y_onehot[np.arange(n_samples), y_int] = 1.0

        self.W_ = np.zeros((n_features, n_classes), dtype=np.float64)
        self.b_ = np.zeros(n_classes, dtype=np.float64)

        for _ in range(self.epochs):
            probs = self._softmax(Xs @ self.W_ + self.b_)
            diff = (probs - Y_onehot) / n_samples
            grad_W = Xs.T @ diff + self.reg * self.W_
            grad_b = diff.sum(axis=0)
            self.W_ -= self.lr * grad_W
            self.b_ -= self.lr * grad_b

        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = _to_numpy_2d(X)
        Xs = (X_arr - self.mean_) / self.std_
        return self._softmax(Xs @ self.W_ + self.b_)

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class SoftVotingEnsembleModel:
    """Weighted soft-voting probability ensemble combining multiple fitted classifiers."""

    def __init__(self, models: List[Tuple[str, object]], weights: Optional[List[float]] = None):
        self.models = models
        self.weights = weights or [1.0] * len(models)
        self.classes_: np.ndarray = np.array([])

    def fit(self, X, y) -> "SoftVotingEnsembleModel":
        for _, model in self.models:
            model.fit(X, y)
        self.classes_ = self.models[0][1].classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        total_w = float(sum(self.weights))
        probs = None
        for (_, model), w in zip(self.models, self.weights):
            p = model.predict_proba(X) * (w / total_w)
            probs = p if probs is None else probs + p
        return probs

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
