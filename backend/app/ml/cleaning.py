from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from app.utils.file_loader import to_json_safe


def preview_or_apply_cleaning(
    df: pd.DataFrame,
    operation_type: str,
    column_name: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    apply_changes: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Preview the exact impact of a cleaning operation (affected rows, before/after summary)
    and optionally return the transformed DataFrame. Never mutates input df in-place.
    """
    params = params or {}
    work = df.copy()
    n_before = len(work)

    if operation_type == "remove_duplicates":
        subset_cols = params.get("subset") or None
        keep = params.get("keep", "first")
        dup_mask = work.duplicated(subset=subset_cols, keep=keep)
        affected = int(dup_mask.sum())
        summary_before = f"{n_before:,} total rows ({affected:,} duplicates)"
        summary_after = f"{n_before - affected:,} rows after removing {affected:,} duplicates"
        if apply_changes:
            work = work.loc[~dup_mask].copy()
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name or "ALL_COLUMNS",
            "affected_rows": affected,
            "rows_before": n_before,
            "rows_after": n_before - affected,
            "previous_summary": summary_before,
            "new_summary": summary_after,
            "sample_affected_indices": [int(i) for i in work.index[dup_mask].tolist()[:15]] if not apply_changes else [],
        })

    if not column_name or column_name not in work.columns:
        raise ValueError(f"Column '{column_name}' is required and must exist in the dataset.")

    s = work[column_name]

    if operation_type == "impute_numeric":
        strategy = params.get("strategy", "median")
        num_s = pd.to_numeric(
            s if pd.api.types.is_numeric_dtype(s) else s.astype(str).str.replace(r"[$,%]", "", regex=True),
            errors="coerce",
        )
        missing_mask = num_s.isna()
        affected = int(missing_mask.sum())
        if strategy == "drop_rows":
            summary_before = f"{affected:,} missing values in '{column_name}' across {n_before:,} rows"
            summary_after = f"Drop {affected:,} rows -> {n_before - affected:,} remaining rows"
            rows_after = n_before - affected
            if apply_changes:
                work = work.loc[~missing_mask].copy()
                work[column_name] = num_s.loc[work.index]
        else:
            if strategy == "mean":
                fill_val = float(num_s.mean()) if num_s.notna().any() else 0.0
            elif strategy == "constant":
                fill_val = float(params.get("constant_value", 0.0))
            else:
                fill_val = float(num_s.median()) if num_s.notna().any() else 0.0
            fill_val = round(fill_val, 4)
            summary_before = f"{affected:,} missing/non-numeric entries in '{column_name}'"
            summary_after = f"Imputed {affected:,} values using {strategy} ({fill_val})"
            rows_after = n_before
            if apply_changes:
                work[column_name] = num_s.fillna(fill_val)
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name,
            "affected_rows": affected,
            "rows_before": n_before,
            "rows_after": rows_after,
            "previous_summary": summary_before,
            "new_summary": summary_after,
        })

    if operation_type == "impute_categorical":
        strategy = params.get("strategy", "mode")
        missing_mask = s.isna() | (s.astype(str).str.strip() == "")
        affected = int(missing_mask.sum())
        if strategy == "drop_rows":
            summary_before = f"{affected:,} missing values in '{column_name}'"
            summary_after = f"Drop {affected:,} rows -> {n_before - affected:,} remaining rows"
            rows_after = n_before - affected
            if apply_changes:
                work = work.loc[~missing_mask].copy()
        else:
            if strategy == "constant":
                fill_val = str(params.get("constant_value", "Unknown"))
            else:
                non_empty = s.loc[~missing_mask].astype(str)
                fill_val = str(non_empty.mode().iloc[0]) if not non_empty.empty else "Unknown"
            summary_before = f"{affected:,} missing values in '{column_name}'"
            summary_after = f"Imputed {affected:,} values using {strategy} ('{fill_val}')"
            rows_after = n_before
            if apply_changes:
                work.loc[missing_mask, column_name] = fill_val
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name,
            "affected_rows": affected,
            "rows_before": n_before,
            "rows_after": rows_after,
            "previous_summary": summary_before,
            "new_summary": summary_after,
        })

    if operation_type == "standardize_text":
        mode = params.get("mode", "trim_title")
        non_null = s.notna()
        orig_str = s.loc[non_null].astype(str)
        if mode == "trim_lower":
            transformed = orig_str.str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
        elif mode == "trim_upper":
            transformed = orig_str.str.strip().str.replace(r"\s+", " ", regex=True).str.upper()
        elif mode == "strip_currency":
            transformed = orig_str.str.strip().str.replace(r"[$,%\s]", "", regex=True)
        else:
            transformed = orig_str.str.strip().str.replace(r"\s+", " ", regex=True).str.title()

        changed_mask = orig_str != transformed
        affected = int(changed_mask.sum())
        summary_before = f"{orig_str.nunique()} distinct string forms in '{column_name}'"
        summary_after = f"Standardized {affected:,} values ({mode}) -> {transformed.nunique()} distinct forms"
        if apply_changes:
            work.loc[non_null, column_name] = transformed
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name,
            "affected_rows": affected,
            "rows_before": n_before,
            "rows_after": n_before,
            "previous_summary": summary_before,
            "new_summary": summary_after,
        })

    if operation_type == "cast_type":
        target_type = params.get("target_type", "numeric")
        if target_type == "numeric":
            cleaned = s.astype(str).str.replace(r"[$,%\s]", "", regex=True)
            parsed = pd.to_numeric(cleaned, errors="coerce")
            coerced_nulls = int((s.notna() & parsed.isna()).sum())
            affected = int(s.notna().sum())
            summary_before = f"dtype={s.dtype}"
            summary_after = f"Cast '{column_name}' to float64 ({coerced_nulls} unparseable values coerced to NaN)"
            if apply_changes:
                work[column_name] = parsed
        elif target_type == "datetime":
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            coerced_nulls = int((s.notna() & parsed.isna()).sum())
            affected = int(s.notna().sum())
            summary_before = f"dtype={s.dtype}"
            summary_after = f"Standardized '{column_name}' dates to ISO YYYY-MM-DD ({coerced_nulls} invalid dates coerced to NaT)"
            if apply_changes:
                work[column_name] = parsed.dt.strftime("%Y-%m-%d")
        else:
            affected = int(s.notna().sum())
            summary_before = f"dtype={s.dtype}"
            summary_after = f"Cast '{column_name}' to string"
            if apply_changes:
                work[column_name] = s.where(s.isna(), s.astype(str))
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name,
            "affected_rows": affected,
            "rows_before": n_before,
            "rows_after": n_before,
            "previous_summary": summary_before,
            "new_summary": summary_after,
        })

    if operation_type == "range_filter":
        min_v = params.get("min")
        max_v = params.get("max")
        action = params.get("action", "cap")  # cap, drop_rows, set_null
        num_s = pd.to_numeric(s, errors="coerce")
        out_mask = pd.Series(False, index=work.index)
        if min_v is not None and str(min_v) != "":
            out_mask = out_mask | (num_s.notna() & (num_s < float(min_v)))
        if max_v is not None and str(max_v) != "":
            out_mask = out_mask | (num_s.notna() & (num_s > float(max_v)))
        affected = int(out_mask.sum())
        rows_after = n_before - affected if action == "drop_rows" else n_before
        summary_before = f"{affected:,} values outside [{min_v}, {max_v}] in '{column_name}'"
        summary_after = f"Applied '{action}' to {affected:,} out-of-range records"
        if apply_changes:
            if action == "drop_rows":
                work = work.loc[~out_mask].copy()
            elif action == "set_null":
                work.loc[out_mask, column_name] = np.nan
            else:
                clipped = num_s.copy()
                if min_v is not None and str(min_v) != "":
                    clipped = clipped.clip(lower=float(min_v))
                if max_v is not None and str(max_v) != "":
                    clipped = clipped.clip(upper=float(max_v))
                work[column_name] = clipped
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name,
            "affected_rows": affected,
            "rows_before": n_before,
            "rows_after": rows_after,
            "previous_summary": summary_before,
            "new_summary": summary_after,
        })

    if operation_type == "handle_outliers":
        method = params.get("method", "iqr_cap")  # iqr_cap, iqr_remove, zscore_cap
        iqr_mult = float(params.get("iqr_multiplier", 1.5))
        num_s = pd.to_numeric(s, errors="coerce")
        valid = num_s.dropna()
        if valid.empty:
            raise ValueError(f"Column '{column_name}' has no numeric values for outlier handling.")
        if method == "zscore_cap":
            mean, std = float(valid.mean()), float(valid.std() or 1.0)
            lower, upper = mean - 3.0 * std, mean + 3.0 * std
        else:
            q1, q3 = float(valid.quantile(0.25)), float(valid.quantile(0.75))
            iqr = q3 - q1
            lower, upper = q1 - iqr_mult * iqr, q3 + iqr_mult * iqr

        out_mask = num_s.notna() & ((num_s < lower) | (num_s > upper))
        affected = int(out_mask.sum())
        rows_after = n_before - affected if method == "iqr_remove" else n_before
        summary_before = f"{affected:,} statistical outliers outside [{lower:.2f}, {upper:.2f}] in '{column_name}'"
        summary_after = f"Handled {affected:,} outliers via {method}"
        if apply_changes:
            if method == "iqr_remove":
                work = work.loc[~out_mask].copy()
            else:
                work[column_name] = num_s.clip(lower=lower, upper=upper)
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name,
            "affected_rows": affected,
            "rows_before": n_before,
            "rows_after": rows_after,
            "previous_summary": summary_before,
            "new_summary": summary_after,
            "bounds": {"lower": round(lower, 4), "upper": round(upper, 4)},
        })

    if operation_type == "rename_column":
        new_name = str(params.get("new_name", "")).strip()
        if not new_name:
            raise ValueError("A non-empty 'new_name' parameter is required.")
        if new_name in work.columns and new_name != column_name:
            raise ValueError(f"Column '{new_name}' already exists in dataset.")
        summary_before = f"Column '{column_name}'"
        summary_after = f"Renamed to '{new_name}'"
        if apply_changes:
            work = work.rename(columns={column_name: new_name})
        return work, to_json_safe({
            "operation_type": operation_type,
            "column_name": column_name,
            "affected_rows": n_before,
            "rows_before": n_before,
            "rows_after": n_before,
            "previous_summary": summary_before,
            "new_summary": summary_after,
        })

    raise ValueError(f"Unsupported cleaning operation '{operation_type}'.")
