"""
random_forest.py
─────────────────────────────────────────────
Random Forest Classifier implemented FROM SCRATCH
as an ensemble (bagging) of DecisionTreeScratch trees
with random feature subsets — no sklearn.
"""

import numpy as np
from models.decision_tree import DecisionTreeScratch


class RandomForestScratch:
    """
    Random Forest Classifier built by bagging multiple
    DecisionTreeScratch trees, each trained on a bootstrap
    sample with a random subset of features.

    Parameters
    ----------
    n_estimators : int
        Number of trees in the forest.
    max_depth : int
        Maximum depth of each tree.
    min_samples_split : int
        Minimum samples required to split a node in each tree.
    max_features : str or int
        Number of features to consider at each split.
        "sqrt" -> sqrt(n_features), int -> exact count.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(self, n_estimators=15, max_depth=6, min_samples_split=10,
                 max_features="sqrt", random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []          # list of (tree, feature_indices)
        self.n_features = 0

    # ------------------------------------------------------------
    def _get_n_features_to_use(self, n_features):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        elif self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        elif isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        return n_features

    # ------------------------------------------------------------
    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape
        self.n_features = n_features
        self.trees = []

        n_feat_subset = self._get_n_features_to_use(n_features)

        for i in range(self.n_estimators):
            # Bootstrap sample (sampling with replacement)
            sample_indices = rng.choice(n_samples, size=n_samples, replace=True)
            X_sample = X[sample_indices]
            y_sample = y[sample_indices]

            # Random feature subset
            feature_indices = rng.choice(n_features, size=n_feat_subset, replace=False)
            X_subset = X_sample[:, feature_indices]

            tree = DecisionTreeScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
            )
            tree.fit(X_subset, y_sample)

            self.trees.append((tree, feature_indices))

        return self

    # ------------------------------------------------------------
    def predict_proba(self, X):
        """
        Average the predicted probabilities across all trees.
        """
        all_probas = np.zeros((X.shape[0], len(self.trees)))

        for i, (tree, feature_indices) in enumerate(self.trees):
            X_subset = X[:, feature_indices]
            all_probas[:, i] = tree.predict_proba(X_subset)

        return all_probas.mean(axis=1)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    # ------------------------------------------------------------
    def feature_importance(self, feature_names):
        """
        Aggregate feature importance across all trees, mapped back
        to the original feature indices.
        """
        total_importance = np.zeros(self.n_features)

        for tree, feature_indices in self.trees:
            tree_importance = tree._feature_importance_raw
            total = tree_importance.sum()
            if total > 0:
                normalized = tree_importance / total
            else:
                normalized = np.zeros_like(tree_importance)

            for local_idx, global_idx in enumerate(feature_indices):
                total_importance[global_idx] += normalized[local_idx]

        grand_total = total_importance.sum()
        if grand_total == 0:
            total_importance = np.ones(self.n_features) / self.n_features
        else:
            total_importance = total_importance / grand_total

        return sorted(
            [{"feature": f, "importance": float(imp)} for f, imp in zip(feature_names, total_importance)],
            key=lambda d: d["importance"],
            reverse=True,
        )
