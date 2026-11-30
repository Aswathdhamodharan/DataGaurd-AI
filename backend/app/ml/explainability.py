from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from app.utils.file_loader import to_json_safe


def _aggregate_shap_to_original_features(
    shap_row: np.ndarray,
    transformed_names: List[str],
    num_cols: List[str],
    cat_cols: List[str],
) -> Dict[str, float]:
    agg: Dict[str, float] = {c: 0.0 for c in num_cols + cat_cols}
    for name, val in zip(transformed_names, shap_row):
        if name in num_cols:
            agg[name] = agg.get(name, 0.0) + float(val)
        else:
            matched = next((c for c in cat_cols if name.startswith(f"{c}_")), None)
            if matched:
                agg[matched] = agg.get(matched, 0.0) + float(val)
            else:
                agg[name] = agg.get(name, 0.0) + float(val)
    return agg


def explain_single_record(
    artifact_path: Path,
    df: pd.DataFrame,
    row_index: int,
) -> Dict[str, Any]:
    if row_index < 0 or row_index >= len(df):
        raise ValueError(f"Row index {row_index} out of bounds for dataset with {len(df)} rows.")

    bundle = joblib.load(artifact_path)
    pipe = bundle["pipeline"]
    feature_cols = bundle["feature_columns"]
    num_cols = bundle["num_cols"]
    cat_cols = bundle["cat_cols"]
    transformed_names = bundle["transformed_names"]
    task_type = bundle["task_type"]
    class_labels = bundle["class_labels"]
    X_bg_raw = bundle["X_train_sample"]

    preprocessor = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["estimator"]

    row_df = df.iloc[[row_index]].reindex(columns=feature_cols).copy()
    bg_df = X_bg_raw.reindex(columns=feature_cols).copy()
    for col in num_cols:
        if not pd.api.types.is_numeric_dtype(row_df[col]):
            row_df[col] = pd.to_numeric(row_df[col].astype(str).str.replace(r"[$,%]", "", regex=True), errors="coerce")
        if not pd.api.types.is_numeric_dtype(bg_df[col]):
            bg_df[col] = pd.to_numeric(bg_df[col].astype(str).str.replace(r"[$,%]", "", regex=True), errors="coerce")

    X_row = np.asarray(preprocessor.transform(row_df), dtype=float)
    X_bg = np.asarray(preprocessor.transform(bg_df), dtype=float)

    pred = pipe.predict(row_df)[0]
    predicted_label = (
        class_labels[int(pred)]
        if task_type != "regression" and int(pred) < len(class_labels)
        else round(float(pred), 4)
    )
    risk_prob = None
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(row_df)[0]
        risk_prob = round(float(probs[1] if len(probs) == 2 else np.max(probs)), 4)

    method_used = "SHAP"
    base_value = 0.0
    shap_row_vec: np.ndarray

    try:
        estimator_name = estimator.__class__.__name__
        if "Forest" in estimator_name or "Tree" in estimator_name or "GradientBoosting" in estimator_name:
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(X_row)
            ev = explainer.expected_value
            if isinstance(shap_vals, list):
                # Multi-class list of arrays
                target_idx = 1 if len(shap_vals) == 2 else int(pred)
                shap_row_vec = np.asarray(shap_vals[target_idx][0], dtype=float)
                base_value = float(ev[target_idx]) if isinstance(ev, (list, np.ndarray)) else float(ev)
            elif np.ndim(shap_vals) == 3:
                target_idx = 1 if shap_vals.shape[2] == 2 else int(pred)
                shap_row_vec = np.asarray(shap_vals[0, :, target_idx], dtype=float)
                base_value = float(ev[target_idx]) if np.ndim(ev) > 0 else float(ev)
            else:
                shap_row_vec = np.asarray(shap_vals[0], dtype=float)
                base_value = float(ev[0]) if np.ndim(ev) > 0 else float(ev)
        elif "Linear" in estimator_name or "Logistic" in estimator_name:
            explainer = shap.LinearExplainer(estimator, X_bg)
            shap_vals = explainer.shap_values(X_row)
            ev = explainer.expected_value
            if isinstance(shap_vals, list):
                target_idx = 1 if len(shap_vals) == 2 else int(pred)
                shap_row_vec = np.asarray(shap_vals[target_idx][0], dtype=float)
                base_value = float(ev[target_idx]) if np.ndim(ev) > 0 else float(ev)
            elif np.ndim(shap_vals) == 3:
                target_idx = 1 if shap_vals.shape[2] == 2 else int(pred)
                shap_row_vec = np.asarray(shap_vals[0, :, target_idx], dtype=float)
                base_value = float(ev[target_idx]) if np.ndim(ev) > 0 else float(ev)
            else:
                shap_row_vec = np.asarray(shap_vals[0], dtype=float)
                base_value = float(ev[0]) if np.ndim(ev) > 0 else float(ev)
        else:
            raise RuntimeError("Unsupported estimator for fast SHAP; using sensitivity attribution.")
    except Exception:
        method_used = "Permutation / Sensitivity Attribution"
        # Compute local perturbation contribution against background median
        bg_med = np.median(X_bg, axis=0)
        shap_row_vec = np.zeros(X_row.shape[1], dtype=float)
        base_pred = (
            float(estimator.predict_proba(bg_med.reshape(1, -1))[0, 1])
            if hasattr(estimator, "predict_proba") and task_type == "binary_classification"
            else float(estimator.predict(bg_med.reshape(1, -1))[0])
        )
        base_value = base_pred
        for j in range(X_row.shape[1]):
            probe = bg_med.copy()
            probe[j] = X_row[0, j]
            p_val = (
                float(estimator.predict_proba(probe.reshape(1, -1))[0, 1])
                if hasattr(estimator, "predict_proba") and task_type == "binary_classification"
                else float(estimator.predict(probe.reshape(1, -1))[0])
            )
            shap_row_vec[j] = p_val - base_pred

    agg_shap = _aggregate_shap_to_original_features(shap_row_vec, transformed_names, num_cols, cat_cols)

    contributions: List[Dict[str, Any]] = []
    for feat, contrib in agg_shap.items():
        contributions.append({
            "feature": feat,
            "feature_value": to_json_safe(df.iloc[row_index][feat]) if feat in df.columns else None,
            "contribution": round(float(contrib), 4),
            "abs_contribution": round(abs(float(contrib)), 4),
            "direction": "increases_risk" if contrib >= 0 else "decreases_risk",
        })
    contributions.sort(key=lambda x: x["abs_contribution"], reverse=True)

    # Human-readable narrative grounded strictly in actual SHAP/model outputs
    pos_drivers = [c for c in contributions if c["contribution"] > 0][:3]
    neg_drivers = [c for c in contributions if c["contribution"] < 0][:2]

    narrative_parts = []
    if risk_prob is not None:
        narrative_parts.append(
            f"Record #{row_index} received a predicted outcome of '{predicted_label}' (risk probability {risk_prob:.1%})."
        )
    else:
        narrative_parts.append(f"Record #{row_index} received a predicted value of {predicted_label}.")

    if pos_drivers:
        pos_str = ", ".join(
            f"{d['feature']} ({d['feature_value']}, +{d['contribution']:.3f})" for d in pos_drivers
        )
        narrative_parts.append(f"Upward model contribution was driven primarily by {pos_str}.")
    if neg_drivers:
        neg_str = ", ".join(
            f"{d['feature']} ({d['feature_value']}, {d['contribution']:.3f})" for d in neg_drivers
        )
        narrative_parts.append(f"Offsetting downward contributions came from {neg_str}.")

    return to_json_safe({
        "row_index": int(row_index),
        "method_used": method_used,
        "predicted_outcome": predicted_label,
        "risk_probability": risk_prob,
        "base_value": round(float(base_value), 4),
        "contributions": contributions,
        "narrative_explanation": " ".join(narrative_parts),
        "epistemic_note": (
            "Distinction: Feature correlation measures linear co-movement across the dataset; "
            "model contribution (SHAP) measures how this trained model weighted each feature for this specific prediction; "
            "neither proves real-world causation without controlled domain experimentation."
        ),
        "record_values": {str(c): to_json_safe(df.iloc[row_index][c]) for c in df.columns},
    })


def compute_global_shap_summary(artifact_path: Path, sample_size: int = 80) -> Dict[str, Any]:
    bundle = joblib.load(artifact_path)
    pipe = bundle["pipeline"]
    feature_cols = bundle["feature_columns"]
    num_cols = bundle["num_cols"]
    cat_cols = bundle["cat_cols"]
    transformed_names = bundle["transformed_names"]
    X_bg_raw = bundle["X_train_sample"].head(sample_size).copy()

    for col in num_cols:
        if not pd.api.types.is_numeric_dtype(X_bg_raw[col]):
            X_bg_raw[col] = pd.to_numeric(X_bg_raw[col].astype(str).str.replace(r"[$,%]", "", regex=True), errors="coerce")

    preprocessor = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["estimator"]
    X_mat = np.asarray(preprocessor.transform(X_bg_raw.reindex(columns=feature_cols)), dtype=float)

    method = "SHAP"
    try:
        estimator_name = estimator.__class__.__name__
        if "Forest" in estimator_name or "Tree" in estimator_name or "GradientBoosting" in estimator_name:
            explainer = shap.TreeExplainer(estimator)
            sv = explainer.shap_values(X_mat)
            if isinstance(sv, list):
                sv_arr = np.asarray(sv[1 if len(sv) == 2 else 0], dtype=float)
            elif np.ndim(sv) == 3:
                sv_arr = np.asarray(sv[:, :, 1 if sv.shape[2] == 2 else 0], dtype=float)
            else:
                sv_arr = np.asarray(sv, dtype=float)
        elif "Linear" in estimator_name or "Logistic" in estimator_name:
            explainer = shap.LinearExplainer(estimator, X_mat)
            sv = explainer.shap_values(X_mat)
            if isinstance(sv, list):
                sv_arr = np.asarray(sv[1 if len(sv) == 2 else 0], dtype=float)
            elif np.ndim(sv) == 3:
                sv_arr = np.asarray(sv[:, :, 1 if sv.shape[2] == 2 else 0], dtype=float)
            else:
                sv_arr = np.asarray(sv, dtype=float)
        else:
            raise RuntimeError("Fallback")
        mean_abs = np.mean(np.abs(sv_arr), axis=0)
    except Exception:
        method = "Permutation Importance"
        y_pseudo = estimator.predict(X_mat)
        perm = permutation_importance(estimator, X_mat, y_pseudo, n_repeats=5, random_state=42)
        mean_abs = np.abs(perm.importances_mean)

    agg = _aggregate_shap_to_original_features(mean_abs, transformed_names, num_cols, cat_cols)
    total = sum(abs(v) for v in agg.values()) or 1.0
    items = [
        {"feature": k, "mean_abs_shap": round(abs(v), 4), "normalized_importance": round(abs(v) / total, 4)}
        for k, v in agg.items()
    ]
    items.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
    return to_json_safe({"method": method, "global_importance": items})
