from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from app.ml.preprocessing import build_preprocessor, infer_column_types
from app.utils.file_loader import to_json_safe


def run_anomaly_detection(
    df: pd.DataFrame,
    algorithm: str = "isolation_forest",
    contamination: float = 0.05,
    feature_columns: Optional[List[str]] = None,
    random_seed: int = 42,
    export_csv_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run unsupervised anomaly detection (Isolation Forest or Local Outlier Factor)
    using a full preprocessing pipeline (imputation, scaling, one-hot encoding).
    """
    if len(df) < 10:
        raise ValueError("At least 10 records are required for unsupervised anomaly detection.")

    inferred = infer_column_types(df)
    if feature_columns:
        selected = [c for c in feature_columns if c in df.columns]
    else:
        selected = inferred["numerical"] + [
            c for c in inferred["categorical"] if df[c].nunique(dropna=True) <= 25
        ]
        if not selected:
            selected = inferred["numerical"]

    if not selected:
        raise ValueError("No suitable numerical or categorical columns available for anomaly detection.")

    # Coerce numeric-like string columns before preprocessing
    work_df = df[selected].copy()
    for col in selected:
        if col in inferred["numerical"] and not pd.api.types.is_numeric_dtype(work_df[col]):
            work_df[col] = pd.to_numeric(
                work_df[col].astype(str).str.replace(r"[$,%]", "", regex=True),
                errors="coerce",
            )

    preprocessor, num_cols, cat_cols = build_preprocessor(work_df, selected, scale_numeric=True)
    X_transformed = preprocessor.fit_transform(work_df)

    # Guard contamination bounds for small datasets
    eff_contamination = min(max(float(contamination), 0.01), 0.49)

    if algorithm == "lof":
        n_neighbors = min(20, max(2, len(df) - 1))
        model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=eff_contamination)
        preds = model.fit_predict(X_transformed)
        # negative_outlier_factor_ is more negative for outliers; invert so higher = more anomalous
        raw_scores = -model.negative_outlier_factor_
    else:
        model = IsolationForest(
            contamination=eff_contamination,
            random_state=random_seed,
            n_estimators=150,
        )
        preds = model.fit_predict(X_transformed)
        # decision_function < 0 means anomaly; invert so higher = more anomalous
        raw_scores = -model.decision_function(X_transformed)

    is_anomaly = preds == -1
    anomaly_count = int(is_anomaly.sum())
    total_analyzed = int(len(df))
    anomaly_pct = round((anomaly_count / max(total_analyzed, 1)) * 100.0, 2)

    # Normalize scores to 0..100 for human readability while retaining raw model scores
    s_min, s_max = float(np.min(raw_scores)), float(np.max(raw_scores))
    denom = (s_max - s_min) if (s_max - s_min) > 1e-9 else 1.0
    norm_scores = np.clip(((raw_scores - s_min) / denom) * 100.0, 0.0, 100.0)

    # Compute per-feature z-score deviations on numerical columns to explain why a record is unusual
    num_zscores: Dict[str, np.ndarray] = {}
    for col in num_cols:
        col_vals = pd.to_numeric(work_df[col], errors="coerce")
        med = float(col_vals.median()) if col_vals.notna().any() else 0.0
        filled = col_vals.fillna(med).to_numpy(dtype=float)
        std = float(np.std(filled))
        if std > 1e-9:
            num_zscores[col] = (filled - float(np.mean(filled))) / std
        else:
            num_zscores[col] = np.zeros(len(filled))

    # Build top suspicious records list (up to 100 flagged records ranked by score)
    flagged_indices = np.where(is_anomaly)[0]
    ranked_indices = flagged_indices[np.argsort(-raw_scores[flagged_indices])]

    top_anomalies: List[Dict[str, Any]] = []
    for idx in ranked_indices[:100]:
        contributors: List[Dict[str, Any]] = []
        for col, z_arr in num_zscores.items():
            z_val = float(z_arr[idx])
            if abs(z_val) >= 1.5:
                contributors.append({
                    "column": col,
                    "z_score": round(z_val, 2),
                    "direction": "above_norm" if z_val > 0 else "below_norm",
                    "value": to_json_safe(df.iloc[int(idx)][col]),
                })
        contributors.sort(key=lambda c: abs(c["z_score"]), reverse=True)
        if not contributors and num_cols:
            # Show largest absolute z-score even if < 1.5
            best_col = max(num_zscores.keys(), key=lambda c: abs(float(num_zscores[c][idx])))
            contributors.append({
                "column": best_col,
                "z_score": round(float(num_zscores[best_col][idx]), 2),
                "direction": "above_norm" if num_zscores[best_col][idx] > 0 else "below_norm",
                "value": to_json_safe(df.iloc[int(idx)][best_col]),
            })

        record_preview = {str(c): to_json_safe(df.iloc[int(idx)][c]) for c in df.columns[:12]}
        top_anomalies.append({
            "row_index": int(idx),
            "anomaly_score": round(float(norm_scores[idx]), 2),
            "raw_model_score": round(float(raw_scores[idx]), 4),
            "contributing_columns": contributors[:4],
            "record": record_preview,
        })

    # Score distribution histogram (normal vs anomaly counts across 10 bins)
    hist_bins: List[Dict[str, Any]] = []
    edges = np.linspace(0.0, 100.0, 11)
    for i in range(10):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 9:
            in_bin = (norm_scores >= lo) & (norm_scores <= hi)
        else:
            in_bin = (norm_scores >= lo) & (norm_scores < hi)
        hist_bins.append({
            "range": f"{int(lo)}–{int(hi)}",
            "normal_count": int((in_bin & (~is_anomaly)).sum()),
            "anomaly_count": int((in_bin & is_anomaly).sum()),
        })

    # Save flagged CSV if path provided
    if export_csv_path is not None:
        flagged_df = df.iloc[ranked_indices].copy()
        flagged_df.insert(0, "dataguard_row_index", ranked_indices)
        flagged_df.insert(1, "dataguard_anomaly_score", np.round(norm_scores[ranked_indices], 2))
        flagged_df.to_csv(export_csv_path, index=False)

    return to_json_safe({
        "algorithm": algorithm,
        "contamination": eff_contamination,
        "total_analyzed": total_analyzed,
        "anomaly_count": anomaly_count,
        "normal_count": total_analyzed - anomaly_count,
        "anomaly_percentage": anomaly_pct,
        "features_used": num_cols + cat_cols,
        "score_histogram": hist_bins,
        "top_anomalies": top_anomalies,
        "disclaimer": (
            "Statistical or behavioral anomalies detected by Isolation Forest / LOF represent unusual feature "
            "combinations relative to the majority distribution. An anomaly does not automatically imply fraud, "
            "invalid data, or business risk—flagged records should be investigated by domain analysts."
        ),
    })
