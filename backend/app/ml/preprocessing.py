import re
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_NAME_PATTERNS = re.compile(r"(^id$|_id$|^uuid$|^guid$|customer_id|applicant_id|transaction_id|record_id)", re.I)
DATE_NAME_PATTERNS = re.compile(r"(date|timestamp|created_at|updated_at|_dt$|_time$)", re.I)


def _is_datetime_series(series: pd.Series, col_name: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    sample = series.dropna().astype(str).str.strip()
    if sample.empty:
        return False
    sample = sample.head(200)
    # Require date-like separators or explicit date column name
    looks_like_date = sample.str.contains(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", regex=True)
    if looks_like_date.mean() >= 0.6:
        return True
    if DATE_NAME_PATTERNS.search(col_name):
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return float(parsed.notna().mean()) >= 0.6
    return False


def infer_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Categorize columns into numerical, categorical, datetime, and identifier-like."""
    numerical: List[str] = []
    categorical: List[str] = []
    datetime_cols: List[str] = []
    identifier_cols: List[str] = []

    n_rows = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        if _is_datetime_series(s, col):
            datetime_cols.append(col)
            continue

        if pd.api.types.is_bool_dtype(s):
            categorical.append(col)
            continue

        if pd.api.types.is_numeric_dtype(s):
            # Check if integer ID column
            if ID_NAME_PATTERNS.search(col) and s.nunique(dropna=True) / n_rows > 0.85:
                identifier_cols.append(col)
            else:
                numerical.append(col)
            continue

        # Object / string column: check if mostly numeric disguised as strings
        non_null = s.dropna().astype(str).str.strip()
        if not non_null.empty:
            cleaned_num = non_null.str.replace(r"[$,%]", "", regex=True)
            parsed_num = pd.to_numeric(cleaned_num, errors="coerce")
            if parsed_num.notna().mean() >= 0.85 and not ID_NAME_PATTERNS.search(col):
                numerical.append(col)
                continue

        if ID_NAME_PATTERNS.search(col) and s.nunique(dropna=True) / n_rows > 0.7:
            identifier_cols.append(col)
        else:
            categorical.append(col)

    return {
        "numerical": numerical,
        "categorical": categorical,
        "datetime": datetime_cols,
        "identifier": identifier_cols,
    }


def detect_leakage_risks(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
) -> List[str]:
    warnings: List[str] = []
    if target_column in feature_columns:
        warnings.append(f"Target column '{target_column}' was excluded from features to prevent direct target leakage.")

    for col in feature_columns:
        if ID_NAME_PATTERNS.search(col):
            warnings.append(f"Identifier-like column '{col}' may cause overfitting or spurious memorization.")
        elif pd.api.types.is_numeric_dtype(df[col]) and pd.api.types.is_numeric_dtype(df[target_column]):
            valid = df[[col, target_column]].dropna()
            if len(valid) > 10 and valid[col].std() > 0 and valid[target_column].std() > 0:
                corr = abs(float(valid[col].corr(valid[target_column])))
                if corr >= 0.95:
                    warnings.append(
                        f"Feature '{col}' has extremely high correlation ({corr:.3f}) with '{target_column}'; verify it is not a post-outcome leakage feature."
                    )
    return warnings


def build_preprocessor(
    df: pd.DataFrame,
    feature_columns: List[str],
    scale_numeric: bool = True,
    max_categorical_cardinality: int = 30,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Build a leakage-safe Scikit-learn ColumnTransformer for numerical & categorical features."""
    inferred = infer_column_types(df[feature_columns])
    num_cols = [c for c in feature_columns if c in inferred["numerical"]]
    cat_cols = [
        c
        for c in feature_columns
        if c in inferred["categorical"] and df[c].nunique(dropna=True) <= max_categorical_cardinality
    ]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(steps=num_steps)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("No usable numerical or low-cardinality categorical features remain for modeling.")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, num_cols, cat_cols
