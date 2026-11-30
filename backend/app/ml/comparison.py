from typing import Any, Dict, List, Optional
import pandas as pd
from app.ml.prediction import train_and_evaluate_models
from app.ml.quality_engine import run_quality_engine
from app.utils.file_loader import to_json_safe


def run_before_after_comparison(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    rules: List[Dict[str, Any]],
    target_column: Optional[str] = None,
    feature_columns: Optional[List[str]] = None,
    excluded_columns: Optional[List[str]] = None,
    random_seed: int = 42,
    test_size: float = 0.2,
    selection_metric: str = "auto",
) -> Dict[str, Any]:
    """
    Fair Before & After experimental comparison:
    1) Compares Data Quality dimensions (Completeness, Uniqueness, Validity, Consistency, Overall).
    2) If a target column is supplied, evaluates identical ML algorithms with identical feature definitions
       and identical train/test split indices (intersected safely if rows were dropped).
    """
    q_before = run_quality_engine(original_df, rules)
    q_after = run_quality_engine(cleaned_df, rules)

    quality_comparison = {
        "before": {
            "rows": len(original_df),
            "columns": len(original_df.columns),
            "missing_cells": q_before["raw_counts"]["missing_cells"],
            "duplicate_rows": q_before["raw_counts"]["duplicate_rows"],
            "invalid_cells": q_before["raw_counts"]["invalid_cells"],
            "inconsistent_cells": q_before["raw_counts"]["inconsistent_cells"],
            "total_issues": q_before["total_issues"],
            **q_before["scores"],
        },
        "after": {
            "rows": len(cleaned_df),
            "columns": len(cleaned_df.columns),
            "missing_cells": q_after["raw_counts"]["missing_cells"],
            "duplicate_rows": q_after["raw_counts"]["duplicate_rows"],
            "invalid_cells": q_after["raw_counts"]["invalid_cells"],
            "inconsistent_cells": q_after["raw_counts"]["inconsistent_cells"],
            "total_issues": q_after["total_issues"],
            **q_after["scores"],
        },
        "deltas": {
            "overall_score": round(q_after["scores"]["overall_score"] - q_before["scores"]["overall_score"], 2),
            "completeness_score": round(q_after["scores"]["completeness_score"] - q_before["scores"]["completeness_score"], 2),
            "uniqueness_score": round(q_after["scores"]["uniqueness_score"] - q_before["scores"]["uniqueness_score"], 2),
            "validity_score": round(q_after["scores"]["validity_score"] - q_before["scores"]["validity_score"], 2),
            "consistency_score": round(q_after["scores"]["consistency_score"] - q_before["scores"]["consistency_score"], 2),
        },
    }

    ml_comparison: Optional[Dict[str, Any]] = None
    analytical_summary = (
        f"Data quality changed from {q_before['scores']['overall_score']} to {q_after['scores']['overall_score']} "
        f"({quality_comparison['deltas']['overall_score']:+.2f} pts)."
    )

    if target_column and target_column in original_df.columns and target_column in cleaned_df.columns:
        # Train on original first to establish exact train/test split indices
        orig_ml = train_and_evaluate_models(
            original_df,
            target_column=target_column,
            feature_columns=feature_columns,
            excluded_columns=excluded_columns,
            test_size=test_size,
            random_seed=random_seed,
            selection_metric=selection_metric,
        )
        # Align cleaned_df index to original_df where possible; pass same split_indices
        clean_ml = train_and_evaluate_models(
            cleaned_df,
            target_column=target_column,
            task_type=orig_ml["task_type"],
            feature_columns=orig_ml["feature_columns"],
            excluded_columns=orig_ml["excluded_columns"],
            test_size=test_size,
            random_seed=random_seed,
            selection_metric=orig_ml["selection_metric"],
            forced_split_indices=orig_ml["split_indices"],
        )

        # Pair models by name
        after_map = {m["model_name"]: m for m in clean_ml["models"]}
        model_pairs = []
        for bm in orig_ml["models"]:
            am = after_map.get(bm["model_name"])
            if not am:
                continue
            metric_deltas = {}
            for k, v in bm["metrics"].items():
                if isinstance(v, (int, float)) and isinstance(am["metrics"].get(k), (int, float)):
                    metric_deltas[k] = round(float(am["metrics"][k]) - float(v), 4)
            model_pairs.append({
                "model_name": bm["model_name"],
                "before_metrics": bm["metrics"],
                "after_metrics": am["metrics"],
                "deltas": metric_deltas,
            })

        best_before = next(m for m in orig_ml["models"] if m["is_best"])
        best_after = next(m for m in clean_ml["models"] if m["is_best"])
        key_metric = orig_ml["selection_metric"]
        b_val = best_before["metrics"].get(key_metric)
        a_val = best_after["metrics"].get(key_metric)
        outcome_status = "remained_similar"
        if isinstance(b_val, (int, float)) and isinstance(a_val, (int, float)):
            diff = float(a_val) - float(b_val)
            lower_is_better = key_metric in ("mae", "mse", "rmse")
            if lower_is_better:
                if diff < -0.005:
                    outcome_status = "improved"
                elif diff > 0.005:
                    outcome_status = "declined"
            else:
                if diff > 0.005:
                    outcome_status = "improved"
                elif diff < -0.005:
                    outcome_status = "declined"

        outcome_phrase = {
            "improved": "improved after cleaning",
            "declined": "declined slightly after cleaning (demonstrating that aggressive row removal or imputation can sometimes reduce informative variance)",
            "remained_similar": "remained comparable after cleaning",
        }[outcome_status]

        analytical_summary += (
            f" Using identical features and aligned train/test splits for target '{target_column}', "
            f"primary metric ({key_metric}) {outcome_phrase}: {b_val} -> {a_val}."
        )

        ml_comparison = {
            "target_column": target_column,
            "task_type": orig_ml["task_type"],
            "selection_metric": key_metric,
            "best_before_model": best_before["model_name"],
            "best_after_model": best_after["model_name"],
            "outcome_status": outcome_status,
            "model_pairs": model_pairs,
            "split_preserved": True,
        }

    return to_json_safe({
        "quality_comparison": quality_comparison,
        "ml_comparison": ml_comparison,
        "analytical_summary": analytical_summary,
    })
