"""
Preprocessing utilities.

- Handles missing values
- Encodes categorical features
- Standardizes numeric features
- Train/test split
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_csv(path_or_buffer):
    """Load a CSV from path or file-like object."""
    return pd.read_csv(path_or_buffer)


def preprocess_dataframe(df: pd.DataFrame, target_col: str, test_size: float = 0.2, random_state: int = 42):
    """
    Preprocess a dataframe for binary classification.

    Steps:
        1. Drop rows where target is missing.
        2. Fill numeric NaNs with median, categorical NaNs with mode.
        3. One-hot encode categorical features.
        4. Standardize numeric features.
        5. Train/test split.

    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    df = df.copy()

    # Drop rows where target is missing
    df = df.dropna(subset=[target_col])

    y = df[target_col].values
    X = df.drop(columns=[target_col])

    # Convert target to {0, 1}
    unique = np.unique(y)
    if len(unique) != 2:
        raise ValueError(f"Target column must be binary. Found {len(unique)} unique values.")
    y = (y == unique[1]).astype(np.float64)

    # Split numeric and categorical columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Impute missing values
    for col in numeric_cols:
        X[col] = X[col].fillna(X[col].median())
    for col in categorical_cols:
        mode = X[col].mode()
        X[col] = X[col].fillna(mode.iloc[0] if not mode.empty else "missing")

    # One-hot encode categoricals
    if categorical_cols:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    feature_names = X.columns.tolist()
    X_values = X.values.astype(np.float64)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_values, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Standardize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, feature_names
