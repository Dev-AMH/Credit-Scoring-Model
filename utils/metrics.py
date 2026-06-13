"""
metrics.py
─────────────────────────────────────────────
Evaluation metrics implemented FROM SCRATCH — no sklearn:
  - accuracy, precision, recall, f1
  - confusion matrix
  - ROC curve points + AUC (trapezoidal rule)
─────────────────────────────────────────────
"""

import numpy as np


# ============================================================
# CONFUSION MATRIX
# ============================================================

def confusion_matrix_scratch(y_true, y_pred):
    """
    Returns a 2x2 confusion matrix:
        [[TN, FP],
         [FN, TP]]
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))

    return np.array([[tn, fp], [fn, tp]])


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def accuracy_scratch(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision_scratch(y_true, y_pred):
    cm = confusion_matrix_scratch(y_true, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    denom = tp + fp
    return float(tp / denom) if denom > 0 else 0.0


def recall_scratch(y_true, y_pred):
    cm = confusion_matrix_scratch(y_true, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    denom = tp + fn
    return float(tp / denom) if denom > 0 else 0.0


def f1_scratch(y_true, y_pred):
    p = precision_scratch(y_true, y_pred)
    r = recall_scratch(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return float(2 * p * r / (p + r))


# ============================================================
# ROC CURVE + AUC
# ============================================================

def roc_curve_scratch(y_true, y_scores, n_thresholds=50):
    """
    Compute ROC curve points by sweeping thresholds from 1 -> 0.

    Returns
    -------
    fpr_list, tpr_list : lists of floats describing the ROC curve.
    """
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores)

    thresholds = np.linspace(1.0, 0.0, n_thresholds)
    fpr_list, tpr_list = [], []

    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)

    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))

        tpr = tp / n_pos if n_pos > 0 else 0.0
        fpr = fp / n_neg if n_neg > 0 else 0.0

        fpr_list.append(float(fpr))
        tpr_list.append(float(tpr))

    return fpr_list, tpr_list


def roc_auc_scratch(y_true, y_scores):
    """
    Compute Area Under the ROC Curve using the trapezoidal rule.
    """
    fpr, tpr = roc_curve_scratch(y_true, y_scores, n_thresholds=100)

    # Sort by fpr ascending for correct integration
    points = sorted(zip(fpr, tpr))
    fpr_sorted = [p[0] for p in points]
    tpr_sorted = [p[1] for p in points]

    if hasattr(np, "trapezoid"):
        auc = np.trapezoid(tpr_sorted, fpr_sorted)
    else:
        auc = np.trapz(tpr_sorted, fpr_sorted)  # numpy < 2.0 fallback
    return float(auc)


# ============================================================
# FULL EVALUATION BUNDLE
# ============================================================

def evaluate_model(y_true, y_pred, y_scores):
    """
    Compute all metrics for a single model and return as a dict
    ready for display / comparison.
    """
    fpr, tpr = roc_curve_scratch(y_true, y_scores, n_thresholds=20)

    return {
        "accuracy": accuracy_scratch(y_true, y_pred),
        "precision": precision_scratch(y_true, y_pred),
        "recall": recall_scratch(y_true, y_pred),
        "f1": f1_scratch(y_true, y_pred),
        "roc_auc": roc_auc_scratch(y_true, y_scores),
        "confusion_matrix": confusion_matrix_scratch(y_true, y_pred).tolist(),
        "roc_fpr": fpr,
        "roc_tpr": tpr,
    }
