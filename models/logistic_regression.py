"""
logistic_regression.py
─────────────────────────────────────────────
Logistic Regression implemented FROM SCRATCH
using batch gradient descent — no sklearn.
"""

import numpy as np


class LogisticRegressionScratch:
    """
    Binary Logistic Regression trained via gradient descent.

    Parameters
    ----------
    learning_rate : float
        Step size for gradient descent updates.
    n_iterations : int
        Number of training iterations.
    regularization : float
        L2 regularization strength (lambda). 0 = no regularization.
    """

    def __init__(self, learning_rate=0.1, n_iterations=1000, regularization=0.01):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    # ------------------------------------------------------------
    @staticmethod
    def _sigmoid(z):
        """Numerically stable sigmoid function."""
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    # ------------------------------------------------------------
    def fit(self, X, y):
        """
        Train the model using batch gradient descent.

        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,) with values 0 or 1
        """
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)

            # Gradients (with L2 regularization on weights)
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y)) + (self.regularization / n_samples) * self.weights
            db = (1 / n_samples) * np.sum(y_pred - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Track loss (binary cross-entropy)
            loss = self._compute_loss(y, y_pred)
            self.loss_history.append(loss)

        return self

    # ------------------------------------------------------------
    def _compute_loss(self, y_true, y_pred):
        eps = 1e-15  # avoid log(0)
        y_pred = np.clip(y_pred, eps, 1 - eps)
        bce = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        reg = (self.regularization / (2 * len(y_true))) * np.sum(self.weights ** 2)
        return bce + reg

    # ------------------------------------------------------------
    def predict_proba(self, X):
        """Return probability of class 1 for each sample."""
        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        """Return binary class predictions (0 or 1)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    # ------------------------------------------------------------
    def feature_importance(self, feature_names):
        """
        Return feature importance based on absolute weight magnitude,
        normalized to sum to 1.
        """
        abs_weights = np.abs(self.weights)
        total = abs_weights.sum()
        if total == 0:
            importance = np.ones_like(abs_weights) / len(abs_weights)
        else:
            importance = abs_weights / total

        return sorted(
            [{"feature": f, "importance": float(imp)} for f, imp in zip(feature_names, importance)],
            key=lambda d: d["importance"],
            reverse=True,
        )
