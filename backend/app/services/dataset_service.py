import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from sqlalchemy.orm import Session
from app.core.config import settings
from app.core.logging_config import logger
from app.ml.anomaly_detection import run_anomaly_detection
from app.ml.cleaning import preview_or_apply_cleaning
from app.ml.comparison import run_before_after_comparison
from app.ml.explainability import compute_global_shap_summary, explain_single_record
from app.ml.prediction import predict_records_with_artifact, train_and_evaluate_models
from app.ml.profiling import generate_dataset_profile
from app.ml.quality_engine import infer_default_rules, run_quality_engine
from app.ml.reporting import generate_csv_report, generate_excel_report, generate_pdf_report
from app.models.entities import (
    AnomalyResult,
    BackgroundJob,
    CleaningOperation,
    DataQualityIssue,
    Dataset,
    DatasetProfile,
    GeneratedReport,
    ModelEvaluationResult,
    ModelTrainingRun,
    QualityScoreRecord,
    ValidationRule,
    WorkspaceSession,
    new_uuid,
)
from app.services.sample_data_generator import SAMPLE_CATALOG, ensure_sample_datasets_exist
from app.utils.file_loader import (
    FileValidationError,
    dataframe_records_safe,
    load_dataframe_from_path,
    safe_resolve_within,
    sanitize_filename,
)


def get_or_create_settings(db: Session) -> WorkspaceSession:
    ws = db.query(WorkspaceSession).first()
    if not ws:
        ws = WorkspaceSession(
            session_name="Local Analytics Workspace",
            theme="dark",
            max_upload_mb=settings.DATAGUARD_MAX_UPLOAD_MB,
            default_contamination=0.05,
            default_random_seed=42,
        )
        db.add(ws)
        db.commit()
        db.refresh(ws)
    return ws


def seed_initial_sample_dataset(db: Session) -> None:
    ensure_sample_datasets_exist()
    existing = db.query(Dataset).filter(Dataset.is_sample == True).count()  # noqa: E712
    if existing > 0:
        return
    # Load Customer Loan Risk sample by default so first-time users can explore immediately
    register_sample_dataset(db, "customer_loan")


def register_sample_dataset(db: Session, sample_key: str) -> Dataset:
    ensure_sample_datasets_exist()
    meta = next((s for s in SAMPLE_CATALOG if s["key"] == sample_key), None)
    if not meta:
        raise ValueError(f"Unknown sample dataset '{sample_key}'.")

    # Return existing registered sample if already loaded with same filename & is_sample
    existing = (
        db.query(Dataset)
        .filter(Dataset.is_sample == True, Dataset.original_filename == meta["filename"])  # noqa: E712
        .first()
    )
    if existing:
        return existing

    src_path = settings.sample_dir / meta["filename"]
    dataset_id = new_uuid()
    dest_path = settings.uploads_dir / f"{dataset_id}_{meta['filename']}"
    shutil.copy2(src_path, dest_path)

    df = load_dataframe_from_path(dest_path)
    ds = Dataset(
        id=dataset_id,
        name=meta["name"],
        description=meta["description"],
        original_filename=meta["filename"],
        file_format="csv",
        original_path=str(dest_path),
        row_count=int(len(df)),
        col_count=int(len(df.columns)),
        file_size_bytes=int(dest_path.stat().st_size),
        columns_meta_json=[{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
        is_sample=True,
        is_synthetic=True,
        source_origin=meta["source_origin"],
        recommended_target=meta["recommended_target"],
        current_version="original",
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)

    # Create default validation rules, profile, and quality check immediately
    _seed_default_rules(db, ds, df)
    compute_and_store_profile(db, ds, "original")
    compute_and_store_quality(db, ds, "original")
    return ds


def _seed_default_rules(db: Session, ds: Dataset, df: pd.DataFrame) -> None:
    defaults = infer_default_rules(df)
    for r in defaults:
        db.add(
            ValidationRule(
                dataset_id=ds.id,
                column_name=r["column_name"],
                rule_type=r["rule_type"],
                params_json=r["params"],
                severity=r["severity"],
                description=r["description"],
                enabled=r["enabled"],
            )
        )
    db.commit()


def create_uploaded_dataset(
    db: Session,
    filename: str,
    raw_bytes: bytes,
    dataset_name: Optional[str] = None,
) -> Dataset:
    ws = get_or_create_settings(db)
    max_bytes = ws.max_upload_mb * 1024 * 1024
    if len(raw_bytes) == 0:
        raise FileValidationError("Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        raise FileValidationError(f"File exceeds maximum allowed size of {ws.max_upload_mb} MB.")

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in {".csv", ".xlsx", ".xls"}:
        raise FileValidationError(f"Invalid file extension '{ext}'. Only CSV and Excel (.xlsx/.xls) are supported.")

    dataset_id = new_uuid()
    dest_path = safe_resolve_within(settings.uploads_dir, settings.uploads_dir / f"{dataset_id}_{safe_name}")
    dest_path.write_bytes(raw_bytes)

    try:
        df = load_dataframe_from_path(dest_path)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise

    ds = Dataset(
        id=dataset_id,
        name=dataset_name or Path(safe_name).stem.replace("_", " ").title(),
        description=f"Uploaded {ext.lstrip('.').upper()} dataset ({len(df):,} rows × {len(df.columns)} columns).",
        original_filename=safe_name,
        file_format=ext.lstrip("."),
        original_path=str(dest_path),
        row_count=int(len(df)),
        col_count=int(len(df.columns)),
        file_size_bytes=len(raw_bytes),
        columns_meta_json=[{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
        is_sample=False,
        is_synthetic=False,
        source_origin="User Uploaded File",
        current_version="original",
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)

    _seed_default_rules(db, ds, df)
    compute_and_store_profile(db, ds, "original")
    compute_and_store_quality(db, ds, "original")
    logger.info("Uploaded dataset %s (%d rows x %d cols)", ds.id, ds.row_count, ds.col_count)
    return ds


def load_dataset_df(ds: Dataset, version: str = "original") -> pd.DataFrame:
    if version == "cleaned" and ds.cleaned_path:
        p = safe_resolve_within(settings.storage_path, Path(ds.cleaned_path))
    else:
        p = safe_resolve_within(settings.storage_path, Path(ds.original_path))
    return load_dataframe_from_path(p)


def get_dataset_preview(
    ds: Dataset,
    version: str = "original",
    page: int = 1,
    page_size: int = 25,
    search: Optional[str] = None,
    sort_by: Optional[str] = None,
    sort_dir: str = "asc",
    filter_col: Optional[str] = None,
    filter_val: Optional[str] = None,
) -> Dict[str, Any]:
    df = load_dataset_df(ds, version)
    df_with_idx = df.copy()
    df_with_idx.insert(0, "__row_index", df.index.astype(int))

    if filter_col and filter_col in df.columns and filter_val is not None and filter_val != "":
        mask = df_with_idx[filter_col].astype(str).str.contains(filter_val, case=False, na=False)
        df_with_idx = df_with_idx.loc[mask]

    if search and search.strip():
        q = search.strip()
        str_df = df_with_idx.astype(str)
        row_match = str_df.apply(lambda col: col.str.contains(q, case=False, na=False)).any(axis=1)
        df_with_idx = df_with_idx.loc[row_match]

    if sort_by and sort_by in df.columns:
        df_with_idx = df_with_idx.sort_values(
            by=sort_by,
            ascending=(sort_dir.lower() != "desc"),
            na_position="last",
        )

    total_filtered = int(len(df_with_idx))
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    page = max(1, min(page, total_pages))
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df_with_idx.iloc[start:end]

    return {
        "version": version if (version == "cleaned" and ds.cleaned_path) else "original",
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
        "page": page,
        "page_size": page_size,
        "total_rows": int(len(df)),
        "filtered_rows": total_filtered,
        "total_pages": total_pages,
        "rows": dataframe_records_safe(page_df),
    }


def compute_and_store_profile(db: Session, ds: Dataset, version: str = "original") -> Dict[str, Any]:
    df = load_dataset_df(ds, version)
    profile_data = generate_dataset_profile(df)
    db.query(DatasetProfile).filter(
        DatasetProfile.dataset_id == ds.id, DatasetProfile.version == version
    ).delete()
    rec = DatasetProfile(dataset_id=ds.id, version=version, profile_json=profile_data)
    db.add(rec)
    db.commit()
    return profile_data


def get_rules_dicts(db: Session, dataset_id: str) -> List[Dict[str, Any]]:
    rules = db.query(ValidationRule).filter(ValidationRule.dataset_id == dataset_id).all()
    return [
        {
            "id": r.id,
            "column_name": r.column_name,
            "rule_type": r.rule_type,
            "params": r.params_json or {},
            "severity": r.severity,
            "description": r.description,
            "enabled": r.enabled,
        }
        for r in rules
    ]


def compute_and_store_quality(db: Session, ds: Dataset, version: str = "original") -> Dict[str, Any]:
    df = load_dataset_df(ds, version)
    rules = get_rules_dicts(db, ds.id)
    result = run_quality_engine(df, rules)

    db.query(DataQualityIssue).filter(
        DataQualityIssue.dataset_id == ds.id, DataQualityIssue.version == version
    ).delete()
    db.query(QualityScoreRecord).filter(
        QualityScoreRecord.dataset_id == ds.id, QualityScoreRecord.version == version
    ).delete()

    for iss in result["issues"]:
        db.add(
            DataQualityIssue(
                dataset_id=ds.id,
                version=version,
                issue_code=iss["issue_code"],
                column_name=iss["column_name"],
                category=iss["category"],
                description=iss["description"],
                affected_count=iss["affected_count"],
                severity=iss["severity"],
                suggested_correction=iss["suggested_correction"],
                sample_row_ids_json=iss["sample_row_ids"],
            )
        )

    s = result["scores"]
    db.add(
        QualityScoreRecord(
            dataset_id=ds.id,
            version=version,
            overall_score=s["overall_score"],
            completeness_score=s["completeness_score"],
            uniqueness_score=s["uniqueness_score"],
            validity_score=s["validity_score"],
            consistency_score=s["consistency_score"],
            formula_breakdown_json=result["formula_breakdown"],
            problematic_columns_json=result["problematic_columns"],
            recommendations_json=result["recommendations"],
        )
    )
    db.commit()
    return result


def compute_and_store_anomalies(
    db: Session,
    ds: Dataset,
    version: str = "original",
    algorithm: str = "isolation_forest",
    contamination: float = 0.05,
    feature_columns: Optional[List[str]] = None,
    random_seed: int = 42,
) -> Dict[str, Any]:
    df = load_dataset_df(ds, version)
    flagged_path = settings.processed_dir / f"{ds.id}_{version}_anomalies.csv"
    res = run_anomaly_detection(
        df=df,
        algorithm=algorithm,
        contamination=contamination,
        feature_columns=feature_columns,
        random_seed=random_seed,
        export_csv_path=flagged_path,
    )

    rec = AnomalyResult(
        dataset_id=ds.id,
        version=version,
        algorithm=res["algorithm"],
        contamination=res["contamination"],
        total_analyzed=res["total_analyzed"],
        anomaly_count=res["anomaly_count"],
        anomaly_percentage=res["anomaly_percentage"],
        score_histogram_json=res["score_histogram"],
        top_anomalies_json=res["top_anomalies"],
        features_used_json=res["features_used"],
        flagged_csv_path=str(flagged_path),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    res["id"] = rec.id
    return res


def train_and_store_models(
    db: Session,
    ds: Dataset,
    version: str,
    target_column: str,
    task_type: str = "auto",
    feature_columns: Optional[List[str]] = None,
    excluded_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_seed: int = 42,
    selection_metric: str = "auto",
    algorithms: Optional[List[str]] = None,
) -> Dict[str, Any]:
    df = load_dataset_df(ds, version)
    run_id = new_uuid()
    ml_output = train_and_evaluate_models(
        df=df,
        target_column=target_column,
        task_type=task_type,
        feature_columns=feature_columns,
        excluded_columns=excluded_columns,
        test_size=test_size,
        random_seed=random_seed,
        selection_metric=selection_metric,
        algorithms=algorithms,
        models_dir=settings.models_dir,
        run_id=run_id,
    )

    run_rec = ModelTrainingRun(
        id=run_id,
        dataset_id=ds.id,
        version=version,
        target_column=ml_output["target_column"],
        task_type=ml_output["task_type"],
        feature_columns_json=ml_output["feature_columns"],
        excluded_columns_json=ml_output["excluded_columns"],
        test_size=ml_output["test_size"],
        random_seed=ml_output["random_seed"],
        selection_metric=ml_output["selection_metric"],
        best_model_name=ml_output["best_model_name"],
        split_indices_json=ml_output["split_indices"],
        risk_distribution_json=ml_output["risk_distribution"],
        leakage_warnings_json=ml_output["leakage_warnings"],
        status="Completed",
    )
    db.add(run_rec)

    for m in ml_output["models"]:
        shap_summary = {}
        if m["is_best"] and m["artifact_path"]:
            try:
                shap_summary = compute_global_shap_summary(Path(m["artifact_path"]))
            except Exception:
                shap_summary = {}
        m["shap_summary"] = shap_summary
        db.add(
            ModelEvaluationResult(
                training_run_id=run_id,
                model_name=m["model_name"],
                is_best=m["is_best"],
                metrics_json=m["metrics"],
                feature_importance_json=m["feature_importance"],
                shap_summary_json=shap_summary,
                artifact_path=m["artifact_path"],
            )
        )

    db.commit()
    ml_output["training_run_id"] = run_id
    ml_output["version"] = version
    return ml_output


def get_latest_training_run(db: Session, dataset_id: str, training_run_id: Optional[str] = None) -> Optional[ModelTrainingRun]:
    q = db.query(ModelTrainingRun).filter(ModelTrainingRun.dataset_id == dataset_id)
    if training_run_id:
        return q.filter(ModelTrainingRun.id == training_run_id).first()
    return q.order_by(ModelTrainingRun.created_at.desc()).first()


def serialize_training_run(run: ModelTrainingRun) -> Dict[str, Any]:
    return {
        "training_run_id": run.id,
        "dataset_id": run.dataset_id,
        "version": run.version,
        "target_column": run.target_column,
        "task_type": run.task_type,
        "feature_columns": run.feature_columns_json,
        "excluded_columns": run.excluded_columns_json,
        "test_size": run.test_size,
        "random_seed": run.random_seed,
        "selection_metric": run.selection_metric,
        "best_model_name": run.best_model_name,
        "risk_distribution": run.risk_distribution_json,
        "leakage_warnings": run.leakage_warnings_json,
        "status": run.status,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "models": [
            {
                "id": ev.id,
                "model_name": ev.model_name,
                "is_best": ev.is_best,
                "metrics": ev.metrics_json,
                "feature_importance": ev.feature_importance_json,
                "shap_summary": ev.shap_summary_json,
            }
            for ev in run.evaluations
        ],
    }


def predict_with_run(
    db: Session,
    ds: Dataset,
    training_run_id: Optional[str] = None,
    model_name: Optional[str] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    row_indices: Optional[List[int]] = None,
    version: str = "original",
) -> Dict[str, Any]:
    run = get_latest_training_run(db, ds.id, training_run_id)
    if not run:
        raise ValueError("No trained model run found for this dataset. Train a supervised model first.")

    eval_rec = None
    if model_name:
        eval_rec = next((e for e in run.evaluations if e.model_name == model_name), None)
    if not eval_rec:
        eval_rec = next((e for e in run.evaluations if e.is_best), run.evaluations[0])

    artifact_path = safe_resolve_within(settings.models_dir, Path(eval_rec.artifact_path))
    if records:
        df_in = pd.DataFrame(records)
        preds = predict_records_with_artifact(artifact_path, df_in)
        return {
            "training_run_id": run.id,
            "model_name": eval_rec.model_name,
            "target_column": run.target_column,
            "predictions": preds,
        }

    df = load_dataset_df(ds, version)
    idxs = row_indices if row_indices is not None else list(range(min(15, len(df))))
    valid_idxs = [i for i in idxs if 0 <= i < len(df)]
    sub_df = df.iloc[valid_idxs]
    preds = predict_records_with_artifact(artifact_path, sub_df)
    for idx, p in zip(valid_idxs, preds):
        p["row_index"] = int(idx)
    return {
        "training_run_id": run.id,
        "model_name": eval_rec.model_name,
        "target_column": run.target_column,
        "predictions": preds,
    }


def explain_record_with_run(
    db: Session,
    ds: Dataset,
    row_index: int,
    training_run_id: Optional[str] = None,
    model_name: Optional[str] = None,
    version: str = "original",
) -> Dict[str, Any]:
    run = get_latest_training_run(db, ds.id, training_run_id)
    if not run:
        raise ValueError("No trained model run found for this dataset. Train a supervised model first.")
    eval_rec = None
    if model_name:
        eval_rec = next((e for e in run.evaluations if e.model_name == model_name), None)
    if not eval_rec:
        eval_rec = next((e for e in run.evaluations if e.is_best), run.evaluations[0])

    artifact_path = safe_resolve_within(settings.models_dir, Path(eval_rec.artifact_path))
    df = load_dataset_df(ds, version)
    explanation = explain_single_record(artifact_path, df, row_index)
    explanation["training_run_id"] = run.id
    explanation["model_name"] = eval_rec.model_name
    explanation["target_column"] = run.target_column
    return explanation


def preview_or_execute_cleaning(
    db: Session,
    ds: Dataset,
    operation_type: str,
    column_name: Optional[str],
    params: Dict[str, Any],
    preview_only: bool,
) -> Dict[str, Any]:
    active_version = "cleaned" if ds.cleaned_path else "original"
    current_df = load_dataset_df(ds, active_version)

    new_df, summary = preview_or_apply_cleaning(
        current_df,
        operation_type=operation_type,
        column_name=column_name,
        params=params,
        apply_changes=not preview_only,
    )

    if preview_only:
        return {"preview_only": True, **summary}

    active_steps = (
        db.query(CleaningOperation)
        .filter(CleaningOperation.dataset_id == ds.id, CleaningOperation.reverted == False)  # noqa: E712
        .count()
    )
    next_step = active_steps + 1

    # Save snapshot of state BEFORE this step so undo works cleanly
    snapshot_path = settings.processed_dir / f"{ds.id}_before_step_{next_step}.csv"
    current_df.to_csv(snapshot_path, index=False)

    cleaned_path = settings.processed_dir / f"{ds.id}_cleaned.csv"
    new_df.to_csv(cleaned_path, index=False)

    ds.cleaned_path = str(cleaned_path)
    ds.cleaned_row_count = int(len(new_df))
    ds.cleaned_col_count = int(len(new_df.columns))
    ds.current_version = "cleaned"

    op = CleaningOperation(
        dataset_id=ds.id,
        step_order=next_step,
        operation_type=operation_type,
        column_name=summary.get("column_name"),
        params_json=params,
        previous_summary=summary["previous_summary"],
        new_summary=summary["new_summary"],
        affected_rows=summary["affected_rows"],
        snapshot_path=str(snapshot_path),
        reverted=False,
    )
    db.add(op)
    db.commit()

    # Automatically refresh cleaned profile & cleaned quality score
    profile = compute_and_store_profile(db, ds, "cleaned")
    quality = compute_and_store_quality(db, ds, "cleaned")

    return {
        "preview_only": False,
        "operation_id": op.id,
        "step_order": next_step,
        **summary,
        "updated_quality": quality["scores"],
        "updated_overview": profile["overview"],
    }


def undo_last_cleaning_step(db: Session, ds: Dataset) -> Dict[str, Any]:
    last_op = (
        db.query(CleaningOperation)
        .filter(CleaningOperation.dataset_id == ds.id, CleaningOperation.reverted == False)  # noqa: E712
        .order_by(CleaningOperation.step_order.desc())
        .first()
    )
    if not last_op:
        raise ValueError("No active cleaning operations to undo.")

    last_op.reverted = True
    remaining = (
        db.query(CleaningOperation)
        .filter(
            CleaningOperation.dataset_id == ds.id,
            CleaningOperation.reverted == False,  # noqa: E712
            CleaningOperation.id != last_op.id,
        )
        .count()
    )

    if remaining == 0:
        ds.cleaned_path = None
        ds.cleaned_row_count = None
        ds.cleaned_col_count = None
        ds.current_version = "original"
        db.commit()
        return {"undone_step": last_op.step_order, "current_version": "original", "remaining_steps": 0}

    if last_op.snapshot_path and Path(last_op.snapshot_path).exists():
        snap_df = load_dataframe_from_path(safe_resolve_within(settings.processed_dir, Path(last_op.snapshot_path)))
        cleaned_path = settings.processed_dir / f"{ds.id}_cleaned.csv"
        snap_df.to_csv(cleaned_path, index=False)
        ds.cleaned_path = str(cleaned_path)
        ds.cleaned_row_count = int(len(snap_df))
        ds.cleaned_col_count = int(len(snap_df.columns))
        ds.current_version = "cleaned"

    db.commit()
    compute_and_store_profile(db, ds, "cleaned")
    compute_and_store_quality(db, ds, "cleaned")
    return {"undone_step": last_op.step_order, "current_version": ds.current_version, "remaining_steps": remaining}


def get_before_after_comparison(
    db: Session,
    ds: Dataset,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    orig_df = load_dataset_df(ds, "original")
    cleaned_df = load_dataset_df(ds, "cleaned") if ds.cleaned_path else orig_df.copy()
    rules = get_rules_dicts(db, ds.id)

    latest_run = get_latest_training_run(db, ds.id)
    effective_target = target_column or (latest_run.target_column if latest_run else ds.recommended_target)
    if effective_target and effective_target not in orig_df.columns:
        effective_target = None

    ws = get_or_create_settings(db)
    return run_before_after_comparison(
        original_df=orig_df,
        cleaned_df=cleaned_df,
        rules=rules,
        target_column=effective_target,
        feature_columns=latest_run.feature_columns_json if latest_run else None,
        excluded_columns=latest_run.excluded_columns_json if latest_run else None,
        random_seed=latest_run.random_seed if latest_run else ws.default_random_seed,
        test_size=latest_run.test_size if latest_run else 0.2,
        selection_metric=latest_run.selection_metric if latest_run else "auto",
    )


def build_and_store_report(
    db: Session,
    ds: Dataset,
    report_format: str = "pdf",
) -> GeneratedReport:
    fmt = report_format.lower()
    if fmt not in ("pdf", "csv", "xlsx"):
        raise ValueError("Report format must be one of: pdf, csv, xlsx.")

    version = "cleaned" if ds.cleaned_path else "original"
    profile_rec = (
        db.query(DatasetProfile)
        .filter(DatasetProfile.dataset_id == ds.id, DatasetProfile.version == version)
        .order_by(DatasetProfile.created_at.desc())
        .first()
    )
    profile = profile_rec.profile_json if profile_rec else compute_and_store_profile(db, ds, version)

    quality_score_rec = (
        db.query(QualityScoreRecord)
        .filter(QualityScoreRecord.dataset_id == ds.id, QualityScoreRecord.version == version)
        .order_by(QualityScoreRecord.created_at.desc())
        .first()
    )
    if quality_score_rec:
        issues_recs = (
            db.query(DataQualityIssue)
            .filter(DataQualityIssue.dataset_id == ds.id, DataQualityIssue.version == version)
            .all()
        )
        quality = {
            "scores": {
                "overall_score": quality_score_rec.overall_score,
                "completeness_score": quality_score_rec.completeness_score,
                "uniqueness_score": quality_score_rec.uniqueness_score,
                "validity_score": quality_score_rec.validity_score,
                "consistency_score": quality_score_rec.consistency_score,
            },
            "issues": [
                {
                    "issue_code": i.issue_code,
                    "column_name": i.column_name,
                    "category": i.category,
                    "severity": i.severity,
                    "affected_count": i.affected_count,
                    "description": i.description,
                }
                for i in issues_recs
            ],
            "recommendations": quality_score_rec.recommendations_json,
        }
    else:
        quality = compute_and_store_quality(db, ds, version)

    anom_rec = (
        db.query(AnomalyResult)
        .filter(AnomalyResult.dataset_id == ds.id)
        .order_by(AnomalyResult.created_at.desc())
        .first()
    )
    anomaly = (
        {
            "algorithm": anom_rec.algorithm,
            "contamination": anom_rec.contamination,
            "total_analyzed": anom_rec.total_analyzed,
            "anomaly_count": anom_rec.anomaly_count,
            "anomaly_percentage": anom_rec.anomaly_percentage,
            "top_anomalies": anom_rec.top_anomalies_json,
            "disclaimer": "Anomalies represent statistical deviations requiring domain analyst investigation.",
        }
        if anom_rec
        else None
    )

    run = get_latest_training_run(db, ds.id)
    ml_run = serialize_training_run(run) if run else None

    cleaning_ops = [
        {
            "step_order": op.step_order,
            "operation_type": op.operation_type,
            "column_name": op.column_name,
            "affected_rows": op.affected_rows,
            "previous_summary": op.previous_summary,
            "new_summary": op.new_summary,
            "created_at": op.created_at.isoformat() if op.created_at else "",
        }
        for op in db.query(CleaningOperation)
        .filter(CleaningOperation.dataset_id == ds.id, CleaningOperation.reverted == False)  # noqa: E712
        .order_by(CleaningOperation.step_order.asc())
        .all()
    ]

    comparison = get_before_after_comparison(db, ds) if ds.cleaned_path else None

    dataset_meta = {
        "id": ds.id,
        "name": ds.name,
        "original_filename": ds.original_filename,
        "row_count": ds.row_count,
        "col_count": ds.col_count,
    }

    report_id = new_uuid()
    out_path = settings.reports_dir / f"dataguard_report_{ds.id[:8]}_{report_id[:8]}.{fmt}"
    if fmt == "pdf":
        generate_pdf_report(out_path, dataset_meta, profile, quality, anomaly, ml_run, cleaning_ops, comparison)
    elif fmt == "xlsx":
        generate_excel_report(out_path, dataset_meta, profile, quality, anomaly, ml_run, cleaning_ops, comparison)
    else:
        generate_csv_report(out_path, dataset_meta, quality, ml_run, comparison)

    rec = GeneratedReport(
        id=report_id,
        dataset_id=ds.id,
        report_format=fmt,
        file_path=str(out_path),
        file_size_bytes=int(out_path.stat().st_size),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def create_job(db: Session, dataset_id: Optional[str], job_type: str, message: str = "Queued") -> BackgroundJob:
    job = BackgroundJob(
        dataset_id=dataset_id,
        job_type=job_type,
        status="Pending",
        progress_message=message,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job
