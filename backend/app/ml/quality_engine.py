import re
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from app.ml.preprocessing import infer_column_types
from app.utils.file_loader import to_json_safe


NON_NEGATIVE_HINTS = re.compile(
    r"(age|income|salary|amount|price|cost|quantity|qty|tenure|months|years|score|tickets|payments|days|charges|balance)",
    re.I,
)


def infer_default_rules(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Create sensible, inspectable default validation rules based on column semantics."""
    inferred = infer_column_types(df)
    rules: List[Dict[str, Any]] = []
    for col in inferred["numerical"]:
        if NON_NEGATIVE_HINTS.search(col):
            rules.append({
                "column_name": col,
                "rule_type": "non_negative",
                "params": {},
                "severity": "High",
                "description": f"Values in '{col}' should not be negative.",
                "enabled": True,
            })
        if re.search(r"^age$|customer_age|applicant_age", col, re.I):
            rules.append({
                "column_name": col,
                "rule_type": "range",
                "params": {"min": 18, "max": 120},
                "severity": "High",
                "description": f"Age '{col}' expected between 18 and 120.",
                "enabled": True,
            })
        if re.search(r"credit_score", col, re.I):
            rules.append({
                "column_name": col,
                "rule_type": "range",
                "params": {"min": 300, "max": 850},
                "severity": "High",
                "description": f"Credit score '{col}' expected between 300 and 850.",
                "enabled": True,
            })
        if re.search(r"discount_pct|interest_rate|satisfaction_score", col, re.I):
            if "discount" in col.lower():
                rules.append({
                    "column_name": col,
                    "rule_type": "range",
                    "params": {"min": 0, "max": 100},
                    "severity": "Medium",
                    "description": f"Discount percentage '{col}' expected between 0 and 100.",
                    "enabled": True,
                })
            elif "satisfaction" in col.lower():
                rules.append({
                    "column_name": col,
                    "rule_type": "range",
                    "params": {"min": 1, "max": 5},
                    "severity": "Medium",
                    "description": f"Satisfaction score '{col}' expected between 1 and 5.",
                    "enabled": True,
                })
    for col in inferred["datetime"]:
        rules.append({
            "column_name": col,
            "rule_type": "date_format",
            "params": {},
            "severity": "Medium",
            "description": f"Values in '{col}' must parse as valid calendar dates.",
            "enabled": True,
        })
    return rules


def run_quality_engine(
    df: pd.DataFrame,
    rules: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute all 11 data quality checks (A-K) and compute transparent weighted score (0-100):
    Overall = 0.30 * Completeness + 0.20 * Uniqueness + 0.30 * Validity + 0.20 * Consistency
    """
    n_rows = len(df)
    n_cols = len(df.columns)
    total_cells = max(n_rows * n_cols, 1)
    inferred = infer_column_types(df)
    num_cols = inferred["numerical"]
    cat_cols = inferred["categorical"]
    date_cols = inferred["datetime"]
    id_cols = inferred["identifier"]

    issues: List[Dict[str, Any]] = []
    issue_counter = 1

    def add_issue(
        column_name: str,
        category: str,
        description: str,
        affected_indices: List[int],
        severity: str,
        suggested_correction: str,
    ):
        nonlocal issue_counter
        if not affected_indices and severity != "Low":
            return
        issues.append({
            "issue_code": f"DQ-{issue_counter:03d}",
            "column_name": column_name,
            "category": category,
            "description": description,
            "affected_count": len(affected_indices) if affected_indices else n_rows,
            "severity": severity,
            "suggested_correction": suggested_correction,
            "sample_row_ids": [int(i) for i in affected_indices[:25]],
        })
        issue_counter += 1

    # Track cell violations per dimension for exact score math
    missing_cells = int(df.isna().sum().sum())
    dup_mask = df.duplicated(keep="first")
    duplicate_rows = int(dup_mask.sum())

    invalid_cell_coords = set()  # (row_idx, col_name)
    inconsistent_cell_coords = set()

    # A. Missing values
    for col in df.columns:
        null_idx = df.index[df[col].isna()].tolist()
        if null_idx:
            pct = (len(null_idx) / max(n_rows, 1)) * 100.0
            sev = "Critical" if pct >= 30 else "High" if pct >= 10 else "Medium" if pct >= 2 else "Low"
            role_hint = "median or mean imputation" if col in num_cols else "mode or constant imputation"
            add_issue(
                col,
                "Missing Values",
                f"{len(null_idx):,} missing values ({pct:.1f}%) detected in '{col}'.",
                null_idx,
                sev,
                f"Apply {role_hint}, or remove rows if '{col}' is mandatory.",
            )

    # B. Duplicate records
    if duplicate_rows > 0:
        dup_idx = df.index[dup_mask].tolist()
        pct = (duplicate_rows / max(n_rows, 1)) * 100.0
        sev = "Critical" if pct >= 10 else "High" if pct >= 2 else "Medium"
        add_issue(
            "ALL_COLUMNS",
            "Duplicate Records",
            f"{duplicate_rows:,} exact duplicate rows ({pct:.1f}%) found.",
            dup_idx,
            sev,
            "Deduplicate rows while preserving the first occurrence.",
        )

    # Check duplicate identifier columns
    for col in id_cols:
        non_null = df[col].dropna()
        dup_id_mask = df[col].notna() & df[col].duplicated(keep="first")
        if dup_id_mask.any():
            idx = df.index[dup_id_mask].tolist()
            for r in idx:
                invalid_cell_coords.add((int(r), col))
            add_issue(
                col,
                "Duplicate Identifiers",
                f"Identifier column '{col}' contains {len(idx):,} duplicate non-null IDs.",
                idx,
                "High",
                f"Investigate duplicate '{col}' keys and deduplicate or regenerate unique identifiers.",
            )

    # C. Invalid data types (e.g. object column mostly numeric with non-numeric strings)
    for col in num_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raw = df[col].dropna().astype(str).str.strip()
            cleaned = raw.str.replace(r"[$,%]", "", regex=True)
            parsed = pd.to_numeric(cleaned, errors="coerce")
            bad_mask = parsed.isna()
            if bad_mask.any():
                bad_idx = raw.index[bad_mask].tolist()
                for r in bad_idx:
                    invalid_cell_coords.add((int(r), col))
                add_issue(
                    col,
                    "Invalid Data Types",
                    f"Numeric-expected column '{col}' contains {len(bad_idx):,} non-numeric text entries.",
                    bad_idx,
                    "High",
                    f"Standardize formatting and cast '{col}' to numeric (coercing malformed tokens to null).",
                )

    # E. Invalid date formats
    for col in date_cols:
        non_null = df[col].dropna().astype(str).str.strip()
        if not non_null.empty:
            parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
            bad_idx = non_null.index[parsed.isna()].tolist()
            if bad_idx:
                for r in bad_idx:
                    invalid_cell_coords.add((int(r), col))
                add_issue(
                    col,
                    "Invalid Date Formats",
                    f"{len(bad_idx):,} values in '{col}' could not be parsed as valid dates.",
                    bad_idx,
                    "High",
                    f"Cast '{col}' to ISO datetime or replace unparseable date strings.",
                )

    # Configurable Rules: D (Negative values), F (Unexpected categories), H (Business ranges), Regex/Not-null/Unique
    active_rules = [r for r in (rules or []) if r.get("enabled", True)]
    for rule in active_rules:
        col = rule.get("column_name")
        if col not in df.columns:
            continue
        rtype = rule.get("rule_type")
        params = rule.get("params") or {}
        sev = rule.get("severity", "High")

        if rtype == "non_negative":
            num_s = pd.to_numeric(
                df[col] if pd.api.types.is_numeric_dtype(df[col]) else df[col].astype(str).str.replace(r"[$,%]", "", regex=True),
                errors="coerce",
            )
            bad_idx = df.index[num_s.notna() & (num_s < 0)].tolist()
            if bad_idx:
                for r in bad_idx:
                    invalid_cell_coords.add((int(r), col))
                add_issue(
                    col,
                    "Prohibited Negative Values",
                    f"{len(bad_idx):,} negative values violate the non-negative rule on '{col}'.",
                    bad_idx,
                    sev,
                    f"Apply range validation on '{col}' (min=0) to correct or remove invalid negative values.",
                )

        elif rtype == "range":
            min_v = params.get("min")
            max_v = params.get("max")
            num_s = pd.to_numeric(
                df[col] if pd.api.types.is_numeric_dtype(df[col]) else df[col].astype(str).str.replace(r"[$,%]", "", regex=True),
                errors="coerce",
            )
            mask = pd.Series(False, index=df.index)
            if min_v is not None:
                mask = mask | (num_s.notna() & (num_s < float(min_v)))
            if max_v is not None:
                mask = mask | (num_s.notna() & (num_s > float(max_v)))
            bad_idx = df.index[mask].tolist()
            if bad_idx:
                for r in bad_idx:
                    invalid_cell_coords.add((int(r), col))
                add_issue(
                    col,
                    "Out-of-Range Values",
                    f"{len(bad_idx):,} values in '{col}' fall outside configured range [{min_v}, {max_v}].",
                    bad_idx,
                    sev,
                    f"Apply range filter on '{col}' to cap, nullify, or drop out-of-bounds records.",
                )

        elif rtype == "allowed_values":
            allowed = set(str(x) for x in params.get("values", []))
            if allowed:
                s = df[col].dropna().astype(str)
                bad_idx = s.index[~s.isin(allowed)].tolist()
                if bad_idx:
                    for r in bad_idx:
                        invalid_cell_coords.add((int(r), col))
                    add_issue(
                        col,
                        "Unexpected Categorical Values",
                        f"{len(bad_idx):,} entries in '{col}' are not in the configured allowed set.",
                        bad_idx,
                        sev,
                        f"Standardize text formatting or map unexpected values in '{col}'.",
                    )

        elif rtype == "date_format":
            # Already checked above for datetime columns; enforce if rule targets another column
            if col not in date_cols:
                s = df[col].dropna().astype(str).str.strip()
                parsed = pd.to_datetime(s, errors="coerce", format="mixed")
                bad_idx = s.index[parsed.isna()].tolist()
                if bad_idx:
                    for r in bad_idx:
                        invalid_cell_coords.add((int(r), col))
                    add_issue(
                        col,
                        "Invalid Date Formats",
                        f"{len(bad_idx):,} values in '{col}' failed date format validation.",
                        bad_idx,
                        sev,
                        f"Standardize '{col}' date strings to YYYY-MM-DD.",
                    )

        elif rtype == "regex_format":
            pattern = params.get("pattern")
            if pattern:
                s = df[col].dropna().astype(str)
                bad_idx = s.index[~s.str.match(pattern)].tolist()
                if bad_idx:
                    for r in bad_idx:
                        invalid_cell_coords.add((int(r), col))
                    add_issue(
                        col,
                        "Pattern Format Violation",
                        f"{len(bad_idx):,} entries in '{col}' do not match expected pattern '{pattern}'.",
                        bad_idx,
                        sev,
                        f"Standardize formatting in '{col}' to match required pattern.",
                    )

        elif rtype == "not_null":
            bad_idx = df.index[df[col].isna()].tolist()
            if bad_idx:
                for r in bad_idx:
                    invalid_cell_coords.add((int(r), col))
                add_issue(
                    col,
                    "Required Field Missing",
                    f"Required column '{col}' has {len(bad_idx):,} null entries.",
                    bad_idx,
                    sev,
                    f"Impute or drop rows missing required field '{col}'.",
                )

        elif rtype == "unique":
            bad_idx = df.index[df[col].notna() & df[col].duplicated(keep="first")].tolist()
            if bad_idx:
                for r in bad_idx:
                    invalid_cell_coords.add((int(r), col))
                add_issue(
                    col,
                    "Uniqueness Constraint Violation",
                    f"Column '{col}' has {len(bad_idx):,} duplicate values violating uniqueness.",
                    bad_idx,
                    sev,
                    f"Deduplicate rows by '{col}'.",
                )

    # F & G. Inconsistent formatting & casing variants in categorical columns
    for col in cat_cols:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        # Leading/trailing whitespace or internal multi-spaces
        ws_mask = (s != s.str.strip()) | s.str.contains(r"\s{2,}", regex=True)
        ws_idx = s.index[ws_mask].tolist()
        if ws_idx:
            for r in ws_idx:
                inconsistent_cell_coords.add((int(r), col))
            add_issue(
                col,
                "Inconsistent Formatting",
                f"{len(ws_idx):,} values in '{col}' have extra leading, trailing, or repeated whitespace.",
                ws_idx,
                "Low",
                f"Apply text standardization (trim & normalize case) on '{col}'.",
            )

        # Case-folding collisions (e.g., "Rent" vs "RENT" vs "rent")
        stripped = s.str.strip()
        lowered = stripped.str.lower()
        grouped = pd.DataFrame({"orig": stripped, "low": lowered}).groupby("low")["orig"].nunique()
        colliding_lower = grouped[grouped > 1].index.tolist()
        if colliding_lower:
            col_idx = s.index[lowered.isin(colliding_lower)].tolist()
            # Count minority variant rows for inconsistent penalty
            majority_map = (
                pd.DataFrame({"orig": stripped, "low": lowered})
                .groupby("low")["orig"]
                .agg(lambda x: x.value_counts().index[0])
                .to_dict()
            )
            minority_idx = s.index[lowered.isin(colliding_lower) & (stripped != lowered.map(majority_map))].tolist()
            for r in minority_idx:
                inconsistent_cell_coords.add((int(r), col))
            add_issue(
                col,
                "Inconsistent Casing / Variants",
                f"'{col}' contains mixed-case categorical variants (e.g., {', '.join(stripped[lowered.isin(colliding_lower)].unique()[:4])}).",
                minority_idx or col_idx,
                "Medium",
                f"Standardize text casing in '{col}' (e.g., Title Case or lowercase).",
            )

        # Currency or percent symbols embedded in string values where numeric was expected? Already handled if numeric; check rare categories (<1% and count <= 2) as informational
        vc = stripped.value_counts()
        if 2 <= len(vc) <= 25:
            rare = vc[(vc <= 2) & (vc / len(stripped) < 0.01)].index.tolist()
            if rare:
                rare_idx = s.index[stripped.isin(rare)].tolist()
                add_issue(
                    col,
                    "Unexpected Categorical Values",
                    f"'{col}' has {len(rare)} ultra-rare category value(s) ({', '.join(rare[:3])}) affecting {len(rare_idx)} rows—verify for typos.",
                    rare_idx,
                    "Low",
                    f"Review rare category labels in '{col}' for potential spelling errors.",
                )

    # I. Constant columns
    for col in df.columns:
        if df[col].nunique(dropna=True) <= 1:
            add_issue(
                col,
                "Constant Column",
                f"Column '{col}' has <= 1 distinct non-null value and carries zero predictive variance.",
                [],
                "Low",
                f"Exclude '{col}' from machine learning features or drop it if unnecessary.",
            )

    # J. High-cardinality categorical columns
    for col in cat_cols:
        nunique = int(df[col].nunique(dropna=True))
        if n_rows >= 20 and nunique > 50 and (nunique / max(n_rows, 1)) > 0.5:
            add_issue(
                col,
                "High-Cardinality Column",
                f"Categorical column '{col}' has {nunique:,} distinct values ({(nunique/n_rows)*100:.1f}% unique).",
                [],
                "Medium",
                f"Exclude '{col}' from one-hot encoding or treat it as an identifier/text field.",
            )

    # K. Statistical outliers & cross-column consistency checks (flagged with statistical justification, NOT marked invalid)
    for col in num_cols:
        num_s = pd.to_numeric(
            df[col] if pd.api.types.is_numeric_dtype(df[col]) else df[col].astype(str).str.replace(r"[$,%]", "", regex=True),
            errors="coerce",
        ).dropna()
        if len(num_s) >= 20 and num_s.std() > 0:
            q1 = float(num_s.quantile(0.25))
            q3 = float(num_s.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 3.0 * iqr
                upper = q3 + 3.0 * iqr
                ext_mask = (num_s < lower) | (num_s > upper)
                ext_idx = num_s.index[ext_mask].tolist()
                if ext_idx:
                    add_issue(
                        col,
                        "Statistical Outliers (Review Required)",
                        f"{len(ext_idx):,} extreme observations in '{col}' exceed 3.0×IQR bounds [{lower:.2f}, {upper:.2f}]. Note: Statistical outliers are not automatically invalid and require domain review.",
                        ext_idx,
                        "Low",
                        f"Inspect extreme values in '{col}'; cap or filter only if verified as measurement/entry errors.",
                    )

    # Cross-column logical consistency checks (if matching columns exist)
    if "total_charges" in df.columns and "monthly_charges" in df.columns and "tenure_months" in df.columns:
        tc = pd.to_numeric(df["total_charges"], errors="coerce")
        mc = pd.to_numeric(df["monthly_charges"], errors="coerce")
        tm = pd.to_numeric(df["tenure_months"], errors="coerce")
        incons_mask = tc.notna() & mc.notna() & tm.notna() & (tm >= 2) & (tc < mc * 0.5)
        idx = df.index[incons_mask].tolist()
        if idx:
            for r in idx:
                inconsistent_cell_coords.add((int(r), "total_charges"))
            add_issue(
                "total_charges",
                "Potentially Inconsistent Records",
                f"{len(idx):,} records have total_charges less than half of a single monthly charge despite tenure >= 2 months.",
                idx,
                "Medium",
                "Verify billing calculation between monthly_charges, tenure_months, and total_charges.",
            )

    if "loan_amount" in df.columns and "annual_income" in df.columns:
        la = pd.to_numeric(df["loan_amount"], errors="coerce")
        ai = pd.to_numeric(df["annual_income"], errors="coerce")
        incons_mask = la.notna() & ai.notna() & (ai > 0) & (la > ai * 20)
        idx = df.index[incons_mask].tolist()
        if idx:
            for r in idx:
                inconsistent_cell_coords.add((int(r), "loan_amount"))
            add_issue(
                "loan_amount",
                "Potentially Inconsistent Records",
                f"{len(idx):,} records request loan_amount > 20× annual_income.",
                idx,
                "Medium",
                "Audit income/loan ratio anomalies for unit mismatch (e.g., monthly vs annual income).",
            )

    # Transparent Weighted Quality Score (0 - 100)
    completeness_score = round(max(0.0, 100.0 * (1.0 - missing_cells / total_cells)), 2)
    uniqueness_score = round(max(0.0, 100.0 * (1.0 - duplicate_rows / max(n_rows, 1))), 2)
    validity_score = round(max(0.0, 100.0 * (1.0 - len(invalid_cell_coords) / total_cells)), 2)
    consistency_score = round(max(0.0, 100.0 * (1.0 - len(inconsistent_cell_coords) / total_cells)), 2)

    overall_score = round(
        0.30 * completeness_score
        + 0.20 * uniqueness_score
        + 0.30 * validity_score
        + 0.20 * consistency_score,
        2,
    )

    # Problematic columns ranking
    col_issue_map: Dict[str, Dict[str, Any]] = {}
    for iss in issues:
        col = iss["column_name"]
        if col == "ALL_COLUMNS":
            continue
        entry = col_issue_map.setdefault(col, {"column": col, "issue_count": 0, "affected_records": 0, "max_severity": "Low"})
        entry["issue_count"] += 1
        entry["affected_records"] += int(iss["affected_count"])
        sev_rank = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}
        if sev_rank.get(iss["severity"], 0) > sev_rank.get(entry["max_severity"], 0):
            entry["max_severity"] = iss["severity"]

    problematic_columns = sorted(
        col_issue_map.values(),
        key=lambda x: (x["affected_records"], x["issue_count"]),
        reverse=True,
    )[:10]

    recommendations: List[str] = []
    if duplicate_rows > 0:
        recommendations.append(f"Remove {duplicate_rows:,} exact duplicate records to improve uniqueness from {uniqueness_score}% to 100%.")
    if missing_cells > 0:
        recommendations.append(f"Impute or filter {missing_cells:,} missing values to raise completeness from {completeness_score}%.")
    if len(invalid_cell_coords) > 0:
        recommendations.append(f"Remediate {len(invalid_cell_coords):,} rule/type violations across affected columns to improve validity ({validity_score}%).")
    if len(inconsistent_cell_coords) > 0:
        recommendations.append(f"Standardize text formatting and review {len(inconsistent_cell_coords):,} inconsistent entries to boost consistency ({consistency_score}%).")
    if not recommendations:
        recommendations.append("Dataset passes all active quality checks with high structural integrity.")

    severity_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    for iss in issues:
        severity_counts[iss["severity"]] = severity_counts.get(iss["severity"], 0) + 1

    formula_breakdown = {
        "formula": "Overall = 0.30 × Completeness + 0.20 × Uniqueness + 0.30 × Validity + 0.20 × Consistency",
        "dimensions": [
            {
                "name": "Completeness",
                "weight": 0.30,
                "score": completeness_score,
                "weighted_contribution": round(0.30 * completeness_score, 2),
                "detail": f"{total_cells - missing_cells:,} / {total_cells:,} non-missing cells",
            },
            {
                "name": "Uniqueness",
                "weight": 0.20,
                "score": uniqueness_score,
                "weighted_contribution": round(0.20 * uniqueness_score, 2),
                "detail": f"{n_rows - duplicate_rows:,} / {n_rows:,} unique rows",
            },
            {
                "name": "Validity",
                "weight": 0.30,
                "score": validity_score,
                "weighted_contribution": round(0.30 * validity_score, 2),
                "detail": f"{total_cells - len(invalid_cell_coords):,} / {total_cells:,} rule-compliant cells",
            },
            {
                "name": "Consistency",
                "weight": 0.20,
                "score": consistency_score,
                "weighted_contribution": round(0.20 * consistency_score, 2),
                "detail": f"{total_cells - len(inconsistent_cell_coords):,} / {total_cells:,} format/cross-field consistent cells",
            },
        ],
    }

    return to_json_safe({
        "scores": {
            "overall_score": overall_score,
            "completeness_score": completeness_score,
            "uniqueness_score": uniqueness_score,
            "validity_score": validity_score,
            "consistency_score": consistency_score,
        },
        "formula_breakdown": formula_breakdown,
        "severity_counts": severity_counts,
        "total_issues": len(issues),
        "issues": issues,
        "problematic_columns": problematic_columns,
        "recommendations": recommendations,
        "raw_counts": {
            "total_rows": n_rows,
            "total_cells": total_cells,
            "missing_cells": missing_cells,
            "duplicate_rows": duplicate_rows,
            "invalid_cells": len(invalid_cell_coords),
            "inconsistent_cells": len(inconsistent_cell_coords),
        },
    })
