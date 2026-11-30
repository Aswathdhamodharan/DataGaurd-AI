from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from app.ml.preprocessing import build_preprocessor, detect_leakage_risks, infer_column_types
from app.utils.file_loader import to_json_safe


def detect_task_type(y: pd.Series) -> str:
    unique_vals = y.dropna().nunique()
    if pd.api.types.is_numeric_dtype(y) and unique_vals > 12:
        return "regression"
    if unique_vals == 2:
        return "binary_classification"
    if 2 < unique_vals <= 12:
        return "multiclass_classification"
    if not pd.api.types.is_numeric_dtype(y):
        return "multiclass_classification"
    return "regression"


def _get_transformed_feature_names(preprocessor, num_cols: List[str], cat_cols: List[str]) -> List[str]:
    names: List[str] = []
    if num_cols:
        names.extend(num_cols)
    if cat_cols:
        try:
            ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
            names.extend(ohe.get_feature_names_out(cat_cols).tolist())
        except Exception:
            names.extend(cat_cols)
    return names


def _aggregate_importance_by_original_feature(
    transformed_names: List[str],
    importances: np.ndarray,
    num_cols: List[str],
    cat_cols: List[str],
) -> List[Dict[str, Any]]:
    agg: Dict[str, float] = {c: 0.0 for c in num_cols + cat_cols}
    for name, val in zip(transformed_names, importances):
        if name in num_cols:
            agg[name] = agg.get(name, 0.0) + abs(float(val))
        else:
            matched = next((c for c in cat_cols if name.startswith(f"{c}_")), None)
            if matched:
                agg[matched] = agg.get(matched, 0.0) + abs(float(val))
            else:
                agg[name] = agg.get(name, 0.0) + abs(float(val))
    total = sum(agg.values()) or 1.0
    result = [
        {"feature": feat, "importance": round(val / total, 4), "raw_importance": round(val, 4)}
        for feat, val in agg.items()
    ]
    result.sort(key=lambda x: x["importance"], reverse=True)
    return result


def train_and_evaluate_models(
    df: pd.DataFrame,
    target_column: str,
    task_type: str = "auto",
    feature_columns: Optional[List[str]] = None,
    excluded_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_seed: int = 42,
    selection_metric: str = "auto",
    algorithms: Optional[List[str]] = None,
    models_dir: Optional[Path] = None,
    run_id: str = "run",
    forced_split_indices: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, Any]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in the dataset.")

    # Drop rows where target is missing
    valid_mask = df[target_column].notna()
    clean_df = df.loc[valid_mask].copy()
    if len(clean_df) < 20:
        raise ValueError("At least 20 non-null target records are required to train and evaluate models.")

    inferred = infer_column_types(clean_df)
    excluded = set(excluded_columns or [])
    excluded.add(target_column)

    if feature_columns:
        selected_features = [c for c in feature_columns if c in clean_df.columns and c not in excluded]
    else:
        # Auto-exclude identifier & datetime columns by default to avoid leakage/memorization
        auto_exclude = set(inferred["identifier"]) | set(inferred["datetime"]) | excluded
        selected_features = [c for c in clean_df.columns if c not in auto_exclude]

    if not selected_features:
        raise ValueError("No valid feature columns selected after excluding target/identifiers.")

    leakage_warnings = detect_leakage_risks(clean_df, target_column, selected_features)

    # Coerce numeric-like strings in selected numeric features
    for col in selected_features:
        if col in inferred["numerical"] and not pd.api.types.is_numeric_dtype(clean_df[col]):
            clean_df[col] = pd.to_numeric(
                clean_df[col].astype(str).str.replace(r"[$,%]", "", regex=True),
                errors="coerce",
            )

    y_raw = clean_df[target_column]
    resolved_task = detect_task_type(y_raw) if task_type in (None, "auto") else task_type

    label_encoder: Optional[LabelEncoder] = None
    class_labels: List[str] = []
    if resolved_task in ("binary_classification", "multiclass_classification"):
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_raw.astype(str))
        class_labels = [str(c) for c in label_encoder.classes_.tolist()]
        if len(class_labels) < 2:
            raise ValueError("Classification target must have at least 2 distinct classes.")
        if len(class_labels) == 2:
            resolved_task = "binary_classification"
        else:
            resolved_task = "multiclass_classification"
        y_series = pd.Series(y_encoded, index=clean_df.index)
    else:
        y_num = pd.to_numeric(y_raw, errors="coerce")
        if y_num.isna().any():
            clean_df = clean_df.loc[y_num.notna()].copy()
            y_num = y_num.loc[clean_df.index]
        if len(clean_df) < 20:
            raise ValueError("Not enough numeric target values for regression.")
        y_series = y_num

    # Deterministic train/test split using original DataFrame index labels so before/after matches identically
    indices = clean_df.index.tolist()
    if forced_split_indices:
        train_set = set(forced_split_indices.get("train_indices", []))
        test_set = set(forced_split_indices.get("test_indices", []))
        train_idx = [i for i in indices if i in train_set]
        test_idx = [i for i in indices if i in test_set]
        if len(train_idx) < 10 or len(test_idx) < 5:
            # Fallback to fresh split if cleaning removed too many rows
            stratify_arg = y_series if resolved_task != "regression" and y_series.value_counts().min() >= 2 else None
            train_idx, test_idx = train_test_split(
                indices, test_size=test_size, random_state=random_seed, stratify=stratify_arg
            )
    else:
        stratify_arg = y_series if resolved_task != "regression" and y_series.value_counts().min() >= 2 else None
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=random_seed, stratify=stratify_arg
        )

    X_train = clean_df.loc[train_idx, selected_features]
    X_test = clean_df.loc[test_idx, selected_features]
    y_train = y_series.loc[train_idx].to_numpy()
    y_test = y_series.loc[test_idx].to_numpy()

    # Build model catalog
    if resolved_task in ("binary_classification", "multiclass_classification"):
        catalog = {
            "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=random_seed),
            "Random Forest": lambda: RandomForestClassifier(n_estimators=120, max_depth=10, random_state=random_seed),
            "Decision Tree": lambda: DecisionTreeClassifier(max_depth=8, random_state=random_seed),
            "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=100, random_state=random_seed),
        }
        default_metric = "f1_score"
    else:
        catalog = {
            "Linear Regression": lambda: LinearRegression(),
            "Random Forest Regressor": lambda: RandomForestRegressor(n_estimators=120, max_depth=10, random_state=random_seed),
            "Gradient Boosting Regressor": lambda: GradientBoostingRegressor(n_estimators=100, random_state=random_seed),
        }
        default_metric = "r2"

    chosen_metric = default_metric if selection_metric in (None, "auto") else selection_metric
    if algorithms:
        selected_models = {k: v for k, v in catalog.items() if k in algorithms}
        if not selected_models:
            selected_models = catalog
    else:
        selected_models = catalog

    results: List[Dict[str, Any]] = []
    risk_distribution: Dict[str, int] = {}

    for model_name, estimator_factory in selected_models.items():
        scale_num = model_name in ("Logistic Regression", "Linear Regression")
        preprocessor, num_cols, cat_cols = build_preprocessor(clean_df, selected_features, scale_numeric=scale_num)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator_factory())])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        transformed_names = _get_transformed_feature_names(pipe.named_steps["preprocessor"], num_cols, cat_cols)

        # Extract feature importance
        estimator = pipe.named_steps["estimator"]
        if hasattr(estimator, "feature_importances_"):
            raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
        elif hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float)
            raw_imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            raw_imp = np.ones(len(transformed_names), dtype=float) / max(len(transformed_names), 1)
        feature_importance = _aggregate_importance_by_original_feature(transformed_names, raw_imp, num_cols, cat_cols)

        metrics: Dict[str, Any] = {}
        if resolved_task in ("binary_classification", "multiclass_classification"):
            avg_mode = "binary" if resolved_task == "binary_classification" else "weighted"
            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0))
            rec = float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0))
            cm = confusion_matrix(y_test, y_pred).tolist()

            metrics.update({
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "confusion_matrix": cm,
                "class_labels": class_labels,
            })

            if resolved_task == "binary_classification" and hasattr(pipe, "predict_proba"):
                y_prob = pipe.predict_proba(X_test)[:, 1]
                try:
                    roc_auc = float(roc_auc_score(y_test, y_prob))
                    pr_auc = float(average_precision_score(y_test, y_prob))
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    step = max(1, len(fpr) // 25)
                    roc_points = [
                        {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                        for f, t in zip(fpr[::step], tpr[::step])
                    ]
                    if roc_points[-1]["fpr"] != 1.0:
                        roc_points.append({"fpr": 1.0, "tpr": 1.0})
                    metrics["roc_auc"] = round(roc_auc, 4)
                    metrics["pr_auc"] = round(pr_auc, 4)
                    metrics["roc_curve"] = roc_points
                except Exception:
                    metrics["roc_auc"] = None
                    metrics["pr_auc"] = None
        else:
            mae = float(mean_absolute_error(y_test, y_pred))
            mse = float(mean_squared_error(y_test, y_pred))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_test, y_pred))
            metrics.update({
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
            })

        artifact_path = ""
        if models_dir is not None:
            safe_model_slug = model_name.lower().replace(" ", "_")
            artifact_file = models_dir / f"{run_id}_{safe_model_slug}.joblib"
            joblib.dump(
                {
                    "pipeline": pipe,
                    "label_encoder": label_encoder,
                    "class_labels": class_labels,
                    "feature_columns": selected_features,
                    "num_cols": num_cols,
                    "cat_cols": cat_cols,
                    "transformed_names": transformed_names,
                    "task_type": resolved_task,
                    "target_column": target_column,
                    "X_train_sample": X_train.head(100),
                },
                artifact_file,
            )
            artifact_path = str(artifact_file)

        results.append({
            "model_name": model_name,
            "metrics": metrics,
            "feature_importance": feature_importance,
            "artifact_path": artifact_path,
            "is_best": False,
        })

    # Select best model according to chosen_metric
    lower_is_better = chosen_metric in ("mae", "mse", "rmse")

    def score_key(res: Dict[str, Any]) -> float:
        val = res["metrics"].get(chosen_metric)
        if val is None:
            fallback = "f1_score" if resolved_task != "regression" else "r2"
            val = res["metrics"].get(fallback, 0.0)
        return -float(val) if lower_is_better else float(val)

    best_entry = max(results, key=score_key)
    best_entry["is_best"] = True

    # Compute predicted risk distribution using best saved pipeline across test set
    if best_entry["artifact_path"]:
        bundle = joblib.load(best_entry["artifact_path"])
        best_pipe = bundle["pipeline"]
        if resolved_task == "binary_classification" and hasattr(best_pipe, "predict_proba"):
            probs = best_pipe.predict_proba(X_test)[:, 1]
            low = int((probs < 0.33).sum())
            med = int(((probs >= 0.33) & (probs < 0.66)).sum())
            high = int((probs >= 0.66).sum())
            risk_distribution = {"Low Risk (<0.33)": low, "Medium Risk (0.33–0.66)": med, "High Risk (>=0.66)": high}
        elif resolved_task == "multiclass_classification":
            preds = best_pipe.predict(X_test)
            for p_idx in preds:
                lbl = class_labels[int(p_idx)] if int(p_idx) < len(class_labels) else str(p_idx)
                risk_distribution[lbl] = risk_distribution.get(lbl, 0) + 1
        else:
            preds = best_pipe.predict(X_test)
            q33, q66 = float(np.percentile(preds, 33)), float(np.percentile(preds, 66))
            risk_distribution = {
                f"Low (<={q33:.2f})": int((preds <= q33).sum()),
                f"Medium ({q33:.2f}–{q66:.2f})": int(((preds > q33) & (preds <= q66)).sum()),
                f"High (>{q66:.2f})": int((preds > q66).sum()),
            }

    return to_json_safe({
        "task_type": resolved_task,
        "target_column": target_column,
        "feature_columns": selected_features,
        "excluded_columns": sorted(list(excluded)),
        "test_size": test_size,
        "random_seed": random_seed,
        "selection_metric": chosen_metric,
        "best_model_name": best_entry["model_name"],
        "train_count": len(train_idx),
        "test_count": len(test_idx),
        "split_indices": {"train_indices": [int(i) for i in train_idx], "test_indices": [int(i) for i in test_idx]},
        "risk_distribution": risk_distribution,
        "leakage_warnings": leakage_warnings,
        "models": results,
    })


def predict_records_with_artifact(
    artifact_path: Path,
    df_records: pd.DataFrame,
) -> List[Dict[str, Any]]:
    bundle = joblib.load(artifact_path)
    pipe = bundle["pipeline"]
    feature_cols = bundle["feature_columns"]
    num_cols = bundle["num_cols"]
    task_type = bundle["task_type"]
    class_labels = bundle["class_labels"]

    X = df_records.reindex(columns=feature_cols).copy()
    for col in num_cols:
        if col in X.columns and not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col].astype(str).str.replace(r"[$,%]", "", regex=True), errors="coerce")

    preds = pipe.predict(X)
    probs = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None

    outputs: List[Dict[str, Any]] = []
    for i in range(len(X)):
        if task_type in ("binary_classification", "multiclass_classification"):
            pred_idx = int(preds[i])
            pred_label = class_labels[pred_idx] if pred_idx < len(class_labels) else str(pred_idx)
            prob_map = {}
            risk_score = None
            if probs is not None:
                prob_map = {str(lbl): round(float(probs[i, j]), 4) for j, lbl in enumerate(class_labels)}
                risk_score = round(float(probs[i, 1] if len(class_labels) == 2 else np.max(probs[i])), 4)
            outputs.append({
                "prediction": pred_label,
                "risk_probability": risk_score,
                "probabilities": prob_map,
            })
        else:
            outputs.append({
                "prediction": round(float(preds[i]), 4),
                "risk_probability": None,
                "probabilities": {},
            })
    return to_json_safe(outputs)
