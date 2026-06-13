"""
decision_tree.py
─────────────────────────────────────────────
Decision Tree Classifier implemented FROM SCRATCH
using the CART algorithm (Gini impurity) — no sklearn.
"""

import numpy as np


class _Node:
    """A single node in the decision tree."""

    __slots__ = ("feature_index", "threshold", "left", "right", "value", "samples", "gini")

    def __init__(self, feature_index=None, threshold=None, left=None, right=None,
                 value=None, samples=0, gini=0.0):
        self.feature_index = feature_index   # which feature to split on
        self.threshold = threshold           # split threshold
        self.left = left                     # left subtree (<= threshold)
        self.right = right                   # right subtree (> threshold)
        self.value = value                   # class label if leaf node
        self.samples = samples               # number of samples at this node
        self.gini = gini                     # gini impurity at this node

    def is_leaf(self):
        return self.value is not None


class DecisionTreeScratch:
    """
    Binary Decision Tree Classifier using Gini impurity (CART algorithm).

    Parameters
    ----------
    max_depth : int
        Maximum depth of the tree.
    min_samples_split : int
        Minimum number of samples required to split a node.
    """

    def __init__(self, max_depth=6, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.n_features = 0
        self._feature_importance_raw = None

    # ------------------------------------------------------------
    @staticmethod
    def _gini(y):
        """Gini impurity of a label array."""
        if len(y) == 0:
            return 0.0
        p = np.bincount(y, minlength=2) / len(y)
        return 1.0 - np.sum(p ** 2)

    # ------------------------------------------------------------
    def _best_split(self, X, y):
        """
        Find the best (feature, threshold) split that minimizes
        the weighted Gini impurity of the resulting children.
        """
        n_samples, n_features = X.shape
        best_gini = float("inf")
        best_feature, best_threshold = None, None

        parent_gini = self._gini(y)

        for feature_index in range(n_features):
            values = X[:, feature_index]
            # Candidate thresholds: midpoints between unique sorted values
            unique_vals = np.unique(values)
            if len(unique_vals) <= 1:
                continue

            # Use up to 10 candidate thresholds for efficiency
            if len(unique_vals) > 10:
                percentiles = np.linspace(5, 95, 10)
                thresholds = np.percentile(values, percentiles)
                thresholds = np.unique(thresholds)
            else:
                thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2

            for threshold in thresholds:
                left_mask = values <= threshold
                right_mask = ~left_mask

                n_left, n_right = left_mask.sum(), right_mask.sum()
                if n_left == 0 or n_right == 0:
                    continue

                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_index
                    best_threshold = threshold

        gain = parent_gini - best_gini if best_feature is not None else 0
        return best_feature, best_threshold, gain

    # ------------------------------------------------------------
    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)
        gini = self._gini(y)

        # Stopping conditions
        if (depth >= self.max_depth or n_samples < self.min_samples_split
                or gini == 0.0 or n_samples == 0):
            leaf_value = self._majority_class(y)
            return _Node(value=leaf_value, samples=n_samples, gini=gini)

        feature_index, threshold, gain = self._best_split(X, y)

        if feature_index is None or gain <= 0:
            leaf_value = self._majority_class(y)
            return _Node(value=leaf_value, samples=n_samples, gini=gini)

        # Track feature importance (weighted gain)
        self._feature_importance_raw[feature_index] += gain * n_samples

        left_mask = X[:, feature_index] <= threshold
        right_mask = ~left_mask

        left_node = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_node = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return _Node(
            feature_index=feature_index,
            threshold=threshold,
            left=left_node,
            right=right_node,
            samples=n_samples,
            gini=gini,
        )

    @staticmethod
    def _majority_class(y):
        if len(y) == 0:
            return 0
        counts = np.bincount(y, minlength=2)
        return int(np.argmax(counts))

    # ------------------------------------------------------------
    def fit(self, X, y):
        self.n_features = X.shape[1]
        self._feature_importance_raw = np.zeros(self.n_features)
        y = y.astype(int)
        self.root = self._build_tree(X, y, depth=0)
        return self

    # ------------------------------------------------------------
    def _predict_sample_proba(self, x, node):
        if node.is_leaf():
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._predict_sample_proba(x, node.left)
        else:
            return self._predict_sample_proba(x, node.right)

    def predict(self, X):
        return np.array([self._predict_sample_proba(x, self.root) for x in X])

    def predict_proba(self, X):
        """
        Approximate probability output: walk to the leaf and use the
        class distribution implied by gini impurity at that leaf
        (1 - gini gives a confidence proxy; combined with majority class).
        """
        probas = []
        for x in X:
            node = self.root
            while not node.is_leaf():
                node = node.left if x[node.feature_index] <= node.threshold else node.right
            # Confidence proxy: lower gini = higher confidence in majority class
            confidence = 1.0 - node.gini  # ranges 0.5 (pure split) to 1.0 (pure leaf)
            confidence = max(0.5, min(confidence, 0.99))
            if node.value == 1:
                probas.append(confidence)
            else:
                probas.append(1 - confidence)
        return np.array(probas)

    # ------------------------------------------------------------
    def feature_importance(self, feature_names):
        total = self._feature_importance_raw.sum()
        if total == 0:
            importance = np.ones(self.n_features) / self.n_features
        else:
            importance = self._feature_importance_raw / total

        return sorted(
            [{"feature": f, "importance": float(imp)} for f, imp in zip(feature_names, importance)],
            key=lambda d: d["importance"],
            reverse=True,
        )
