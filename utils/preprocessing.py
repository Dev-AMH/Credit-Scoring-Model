"""
preprocessing.py
─────────────────────────────────────────────
Data preprocessing utilities implemented FROM SCRATCH:
  - Missing value imputation (mean / median / mode)
  - Label encoding for categorical features
  - StandardScaler (z-score normalization)
  - Train/test split
─────────────────────────────────────────────
"""

import numpy as np
import pandas as pd


# ============================================================
# MISSING VALUE HANDLING
# ============================================================

def impute_missing(df: pd.DataFrame, strategy="mean") -> pd.DataFrame:
    """
    Fill missing values column by column.

    - Numeric columns: mean or median (per `strategy`)
    - Categorical columns: mode (most frequent value)
    """
    df = df.copy()

    for col in df.columns:
        if df[col].isna().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            if strategy == "median":
                fill_value = df[col].median()
            else:
                fill_value = df[col].mean()
        else:
            mode_vals = df[col].mode()
            fill_value = mode_vals.iloc[0] if not mode_vals.empty else "missing"

        df[col] = df[col].fillna(fill_value)

    return df


# ============================================================
# CATEGORICAL ENCODING
# ============================================================

class LabelEncoderScratch:
    """Simple label encoder: maps categorical values to integer codes."""

    def __init__(self):
        self.classes_ = {}
        self.inverse_ = {}

    def fit(self, series: pd.Series):
        unique_vals = sorted(series.astype(str).unique())
        self.classes_ = {val: idx for idx, val in enumerate(unique_vals)}
        self.inverse_ = {idx: val for val, idx in self.classes_.items()}
        return self

    def transform(self, series: pd.Series):
        return series.astype(str).map(lambda v: self.classes_.get(v, len(self.classes_))).values

    def fit_transform(self, series: pd.Series):
        self.fit(series)
        return self.transform(series)


def encode_categorical(df: pd.DataFrame, exclude_cols=None):
    """
    Label-encode all non-numeric columns (except those in exclude_cols).
    Returns the encoded dataframe and a dict of fitted encoders per column.
    """
    df = df.copy()
    exclude_cols = exclude_cols or []
    encoders = {}

    for col in df.columns:
        if col in exclude_cols:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            encoder = LabelEncoderScratch()
            df[col] = encoder.fit_transform(df[col])
            encoders[col] = encoder

    return df, encoders


# ============================================================
# FEATURE SCALING
# ============================================================

class StandardScalerScratch:
    """
    StandardScaler implemented from scratch:
        z = (x - mean) / std
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        # Avoid divide-by-zero for constant columns
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray):
        self.fit(X)
        return self.transform(X)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

def train_test_split_scratch(X, y, test_size=0.2, random_state=42):
    """
    Shuffle and split arrays into training and test sets.
    """
    rng = np.random.RandomState(random_state)
    n_samples = X.shape[0]
    indices = rng.permutation(n_samples)

    n_test = int(n_samples * test_size)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# ============================================================
# FULL PREPROCESSING PIPELINE
# ============================================================

def preprocess_dataset(df: pd.DataFrame, target_col: str, impute_strategy="mean"):
    """
    Run the full preprocessing pipeline:
      1. Impute missing values
      2. Encode categorical features (including target if needed)
      3. Split features / target
      4. Scale features with StandardScaler
      5. Train/test split (80/20)

    Returns a dict with all artifacts needed for training and prediction.
    """
    df = df.copy()

    # 1. Impute missing values
    df = impute_missing(df, strategy=impute_strategy)

    # 2. Encode target column if categorical
    target_encoder = None
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        target_encoder = LabelEncoderScratch()
        df[target_col] = target_encoder.fit_transform(df[target_col])

    # Ensure target is binary 0/1
    unique_targets = sorted(df[target_col].unique())
    if len(unique_targets) > 2:
        raise ValueError(
            f"Target column '{target_col}' has {len(unique_targets)} unique values. "
            "Credit scoring requires a binary target (2 classes)."
        )

    # 3. Separate features and target
    feature_cols = [c for c in df.columns if c != target_col]
    X_df = df[feature_cols]
    y = df[target_col].astype(int).values

    # Encode categorical features
    X_df, feature_encoders = encode_categorical(X_df)
    X_raw = X_df.values.astype(float)

    # 4. Scale features
    scaler = StandardScalerScratch()
    X_scaled = scaler.fit_transform(X_raw)

    # 5. Train/test split
    X_train, X_test, y_train, y_test = train_test_split_scratch(X_scaled, y, test_size=0.2)

    # Identify numeric vs categorical features (for reporting)
    numeric_features = [c for c in feature_cols if c not in feature_encoders]
    categorical_features = list(feature_encoders.keys())

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_cols,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "scaler": scaler,
        "feature_encoders": feature_encoders,
        "target_encoder": target_encoder,
        "X_raw_columns": X_df.columns.tolist(),
    }
