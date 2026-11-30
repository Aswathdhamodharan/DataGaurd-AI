from typing import Any, Dict, List
import numpy as np
import pandas as pd
from app.ml.preprocessing import infer_column_types
from app.utils.file_loader import to_json_safe


def generate_dataset_profile(df: pd.DataFrame) -> Dict[str, Any]:
    total_rows = int(len(df))
    total_cols = int(len(df.columns))
    inferred = infer_column_types(df)

    num_cols = inferred["numerical"]
    cat_cols = inferred["categorical"]
    date_cols = inferred["datetime"]
    id_cols = inferred["identifier"]

    total_cells = max(total_rows * total_cols, 1)
    total_missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    column_stats: List[Dict[str, Any]] = []
    missing_by_column: List[Dict[str, Any]] = []
    numerical_distributions: List[Dict[str, Any]] = []
    categorical_distributions: List[Dict[str, Any]] = []

    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        missing_pct = round((missing_count / max(total_rows, 1)) * 100.0, 2)
        unique_count = int(s.nunique(dropna=True))
        cardinality_ratio = round(unique_count / max(total_rows, 1), 4)

        col_role = (
            "numerical"
            if col in num_cols
            else "datetime"
            if col in date_cols
            else "identifier"
            if col in id_cols
            else "categorical"
        )

        missing_by_column.append({
            "column": col,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
        })

        mode_series = s.mode(dropna=True)
        mode_val = to_json_safe(mode_series.iloc[0]) if not mode_series.empty else None

        stat_entry: Dict[str, Any] = {
            "column": col,
            "dtype": str(s.dtype),
            "inferred_role": col_role,
            "non_null_count": int(total_rows - missing_count),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "cardinality_ratio": cardinality_ratio,
            "mode": mode_val,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "q25": None,
            "q75": None,
            "max": None,
        }

        if col in num_cols:
            num_s = pd.to_numeric(
                s if pd.api.types.is_numeric_dtype(s) else s.astype(str).str.replace(r"[$,%]", "", regex=True),
                errors="coerce",
            ).dropna()
            if not num_s.empty:
                stat_entry.update({
                    "mean": round(float(num_s.mean()), 4),
                    "median": round(float(num_s.median()), 4),
                    "std": round(float(num_s.std(ddof=1)) if len(num_s) > 1 else 0.0, 4),
                    "min": round(float(num_s.min()), 4),
                    "q25": round(float(num_s.quantile(0.25)), 4),
                    "q75": round(float(num_s.quantile(0.75)), 4),
                    "max": round(float(num_s.max()), 4),
                })

                # Histogram (up to 12 bins)
                if len(numerical_distributions) < 12:
                    if num_s.nunique() > 1:
                        counts, edges = np.histogram(num_s.to_numpy(dtype=float), bins=min(12, max(4, int(num_s.nunique()))))
                        bins = [
                            {
                                "bin": f"{edges[i]:.2g}–{edges[i+1]:.2g}",
                                "min": round(float(edges[i]), 4),
                                "max": round(float(edges[i + 1]), 4),
                                "count": int(counts[i]),
                            }
                            for i in range(len(counts))
                        ]
                    else:
                        bins = [{"bin": f"{float(num_s.iloc[0]):.2g}", "min": float(num_s.iloc[0]), "max": float(num_s.iloc[0]), "count": int(len(num_s))}]
                    numerical_distributions.append({"column": col, "bins": bins})

        elif col in cat_cols and len(categorical_distributions) < 10:
            vc = s.fillna("<Missing>").astype(str).value_counts().head(10)
            categorical_distributions.append({
                "column": col,
                "categories": [{"label": str(k), "count": int(v)} for k, v in vc.items()],
            })

        column_stats.append(to_json_safe(stat_entry))

    # Correlation Matrix for numerical columns (top 14 numeric cols max for readability)
    corr_cols = [c for c in num_cols if pd.api.types.is_numeric_dtype(df[c])][:14]
    correlation_matrix: Dict[str, Any] = {"columns": corr_cols, "matrix": []}
    if len(corr_cols) >= 2:
        corr_df = df[corr_cols].corr(numeric_only=True).fillna(0.0)
        correlation_matrix["matrix"] = [
            [round(float(corr_df.iloc[i, j]), 3) for j in range(len(corr_cols))]
            for i in range(len(corr_cols))
        ]

    missing_pct_overall = round((total_missing / total_cells) * 100.0, 2)
    dup_pct_overall = round((duplicate_rows / max(total_rows, 1)) * 100.0, 2)
    cols_with_missing = sum(1 for item in missing_by_column if item["missing_count"] > 0)

    summary_text = (
        f"This dataset contains {total_rows:,} records across {total_cols} columns "
        f"({len(num_cols)} numerical, {len(cat_cols)} categorical, {len(date_cols)} date/time, "
        f"and {len(id_cols)} identifier columns). "
        f"Overall missingness is {missing_pct_overall}% ({total_missing:,} missing cells across {cols_with_missing} columns), "
        f"with {duplicate_rows:,} exact duplicate rows ({dup_pct_overall}%)."
    )

    return to_json_safe({
        "overview": {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "numerical_count": len(num_cols),
            "categorical_count": len(cat_cols),
            "datetime_count": len(date_cols),
            "identifier_count": len(id_cols),
            "missing_cells": total_missing,
            "missing_pct": missing_pct_overall,
            "duplicate_rows": duplicate_rows,
            "duplicate_pct": dup_pct_overall,
            "numerical_columns": num_cols,
            "categorical_columns": cat_cols,
            "datetime_columns": date_cols,
            "identifier_columns": id_cols,
        },
        "summary_text": summary_text,
        "column_stats": column_stats,
        "missing_by_column": sorted(missing_by_column, key=lambda x: x["missing_count"], reverse=True),
        "numerical_distributions": numerical_distributions,
        "categorical_distributions": categorical_distributions,
        "correlation_matrix": correlation_matrix,
    })
