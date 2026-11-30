from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from app.core.config import settings
from app.database.session import SessionLocal, get_db
from app.models.entities import (
    AnomalyResult,
    BackgroundJob,
    CleaningOperation,
    DataQualityIssue,
    Dataset,
    DatasetProfile,
    GeneratedReport,
    QualityScoreRecord,
    ValidationRule,
)
from app.schemas.api_schemas import (
    AnomalyDetectionRequest,
    CleaningOperationRequest,
    ExplainRequest,
    PredictRequest,
    QualityCheckRequest,
    SettingsUpdateRequest,
    TrainModelRequest,
    ValidationRuleCreate,
)
from app.services import dataset_service
from app.services.sample_data_generator import SAMPLE_CATALOG
from app.utils.file_loader import FileValidationError, safe_resolve_within

router = APIRouter(prefix="/api")


def _get_dataset_or_404(db: Session, dataset_id: str) -> Dataset:
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return ds


def _serialize_dataset_summary(db: Session, ds: Dataset) -> Dict[str, Any]:
    active_ver = ds.current_version or "original"
    score_rec = (
        db.query(QualityScoreRecord)
        .filter(QualityScoreRecord.dataset_id == ds.id, QualityScoreRecord.version == active_ver)
        .order_by(QualityScoreRecord.created_at.desc())
        .first()
    )
    anom_rec = (
        db.query(AnomalyResult)
        .filter(AnomalyResult.dataset_id == ds.id)
        .order_by(AnomalyResult.created_at.desc())
        .first()
    )
    run_rec = dataset_service.get_latest_training_run(db, ds.id)
    best_eval = next((e for e in run_rec.evaluations if e.is_best), None) if run_rec else None

    return {
        "id": ds.id,
        "name": ds.name,
        "description": ds.description,
        "original_filename": ds.original_filename,
        "file_format": ds.file_format,
        "row_count": ds.row_count,
        "col_count": ds.col_count,
        "cleaned_row_count": ds.cleaned_row_count,
        "cleaned_col_count": ds.cleaned_col_count,
        "file_size_bytes": ds.file_size_bytes,
        "columns": ds.columns_meta_json,
        "is_sample": ds.is_sample,
        "is_synthetic": ds.is_synthetic,
        "source_origin": ds.source_origin,
        "recommended_target": ds.recommended_target,
        "current_version": active_ver,
        "has_cleaned": bool(ds.cleaned_path),
        "created_at": ds.created_at.isoformat() if ds.created_at else None,
        "latest_quality_score": score_rec.overall_score if score_rec else None,
        "latest_anomaly_count": anom_rec.anomaly_count if anom_rec else None,
        "latest_best_model": best_eval.model_name if best_eval else None,
        "latest_best_metrics": best_eval.metrics_json if best_eval else None,
    }


@router.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "service": settings.APP_NAME, "version": settings.APP_VERSION}


@router.get("/samples", tags=["Datasets"])
def list_sample_catalog():
    return {"samples": SAMPLE_CATALOG}


@router.post("/datasets/load-sample/{sample_key}", tags=["Datasets"])
def load_sample_dataset(sample_key: str, db: Session = Depends(get_db)):
    try:
        ds = dataset_service.register_sample_dataset(db, sample_key)
        return _serialize_dataset_summary(db, ds)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/upload", tags=["Datasets"])
async def upload_dataset(
    file: UploadFile = File(...),
    name: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    raw = await file.read()
    try:
        ds = dataset_service.create_uploaded_dataset(db, file.filename, raw, dataset_name=name)
        return _serialize_dataset_summary(db, ds)
    except FileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets", tags=["Datasets"])
def list_datasets(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return {"datasets": [_serialize_dataset_summary(db, d) for d in datasets]}


@router.get("/datasets/{dataset_id}", tags=["Datasets"])
def get_dataset_details(dataset_id: str, db: Session = Depends(get_db)):
    ds = _get_dataset_or_404(db, dataset_id)
    summary = _serialize_dataset_summary(db, ds)

    ver = ds.current_version or "original"
    profile_rec = (
        db.query(DatasetProfile)
        .filter(DatasetProfile.dataset_id == ds.id, DatasetProfile.version == ver)
        .order_by(DatasetProfile.created_at.desc())
        .first()
    )
    score_rec = (
        db.query(QualityScoreRecord)
        .filter(QualityScoreRecord.dataset_id == ds.id, QualityScoreRecord.version == ver)
        .order_by(QualityScoreRecord.created_at.desc())
        .first()
    )
    issues = (
        db.query(DataQualityIssue)
        .filter(DataQualityIssue.dataset_id == ds.id, DataQualityIssue.version == ver)
        .all()
    )
    anom = (
        db.query(AnomalyResult)
        .filter(AnomalyResult.dataset_id == ds.id)
        .order_by(AnomalyResult.created_at.desc())
        .first()
    )
    run = dataset_service.get_latest_training_run(db, ds.id)
    reports = (
        db.query(GeneratedReport)
        .filter(GeneratedReport.dataset_id == ds.id)
        .order_by(GeneratedReport.created_at.desc())
        .all()
    )

    quality_payload = None
    if score_rec:
        sev_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        iss_list = []
        for i in issues:
            sev_counts[i.severity] = sev_counts.get(i.severity, 0) + 1
            iss_list.append({
                "id": i.id,
                "issue_code": i.issue_code,
                "column_name": i.column_name,
                "category": i.category,
                "description": i.description,
                "affected_count": i.affected_count,
                "severity": i.severity,
                "suggested_correction": i.suggested_correction,
                "sample_row_ids": i.sample_row_ids_json,
            })
        quality_payload = {
            "scores": {
                "overall_score": score_rec.overall_score,
                "completeness_score": score_rec.completeness_score,
                "uniqueness_score": score_rec.uniqueness_score,
                "validity_score": score_rec.validity_score,
                "consistency_score": score_rec.consistency_score,
            },
            "formula_breakdown": score_rec.formula_breakdown_json,
            "problematic_columns": score_rec.problematic_columns_json,
            "recommendations": score_rec.recommendations_json,
            "severity_counts": sev_counts,
            "total_issues": len(iss_list),
            "issues": iss_list,
        }

    anomaly_payload = None
    if anom:
        anomaly_payload = {
            "id": anom.id,
            "version": anom.version,
            "algorithm": anom.algorithm,
            "contamination": anom.contamination,
            "total_analyzed": anom.total_analyzed,
            "anomaly_count": anom.anomaly_count,
            "normal_count": anom.total_analyzed - anom.anomaly_count,
            "anomaly_percentage": anom.anomaly_percentage,
            "score_histogram": anom.score_histogram_json,
            "top_anomalies": anom.top_anomalies_json,
            "features_used": anom.features_used_json,
            "disclaimer": (
                "Statistical anomalies represent unusual feature combinations relative to the majority distribution. "
                "An anomaly does not automatically imply fraud, invalid data, or business risk—investigate before acting."
            ),
        }

    return {
        "dataset": summary,
        "profile": profile_rec.profile_json if profile_rec else None,
        "quality": quality_payload,
        "rules": dataset_service.get_rules_dicts(db, ds.id),
        "anomaly": anomaly_payload,
        "latest_ml_run": dataset_service.serialize_training_run(run) if run else None,
        "reports": [
            {
                "id": r.id,
                "report_format": r.report_format,
                "file_size_bytes": r.file_size_bytes,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in reports
        ],
    }


@router.get("/datasets/{dataset_id}/preview", tags=["Datasets"])
def preview_dataset(
    dataset_id: str,
    version: str = Query("original", pattern="^(original|cleaned)$"),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=5, le=200),
    search: Optional[str] = None,
    sort_by: Optional[str] = None,
    sort_dir: str = Query("asc", pattern="^(asc|desc)$"),
    filter_col: Optional[str] = None,
    filter_val: Optional[str] = None,
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        return dataset_service.get_dataset_preview(
            ds,
            version=version,
            page=page,
            page_size=page_size,
            search=search,
            sort_by=sort_by,
            sort_dir=sort_dir,
            filter_col=filter_col,
            filter_val=filter_val,
        )
    except FileValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/download", tags=["Datasets"])
def download_dataset_file(
    dataset_id: str,
    version: str = Query("original", pattern="^(original|cleaned)$"),
    export_format: str = Query("csv", pattern="^(csv|xlsx)$"),
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    df = dataset_service.load_dataset_df(ds, version)
    stem = Path(ds.original_filename).stem
    out_path = settings.processed_dir / f"export_{ds.id[:8]}_{version}.{export_format}"
    if export_format == "xlsx":
        df.to_excel(out_path, index=False, engine="openpyxl")
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        df.to_csv(out_path, index=False)
        media = "text/csv"
    return FileResponse(
        path=str(safe_resolve_within(settings.processed_dir, out_path)),
        media_type=media,
        filename=f"{stem}_{version}.{export_format}",
    )


@router.post("/datasets/{dataset_id}/profile", tags=["Profiling"])
def profile_dataset(
    dataset_id: str,
    version: str = Query("original", pattern="^(original|cleaned)$"),
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    return dataset_service.compute_and_store_profile(db, ds, version)


@router.get("/datasets/{dataset_id}/rules", tags=["Data Quality"])
def list_validation_rules(dataset_id: str, db: Session = Depends(get_db)):
    _get_dataset_or_404(db, dataset_id)
    return {"rules": dataset_service.get_rules_dicts(db, dataset_id)}


@router.post("/datasets/{dataset_id}/rules", tags=["Data Quality"])
def add_validation_rule(dataset_id: str, payload: ValidationRuleCreate, db: Session = Depends(get_db)):
    ds = _get_dataset_or_404(db, dataset_id)
    rule = ValidationRule(
        dataset_id=ds.id,
        column_name=payload.column_name,
        rule_type=payload.rule_type,
        params_json=payload.params,
        severity=payload.severity,
        description=payload.description or f"{payload.rule_type} rule on {payload.column_name}",
        enabled=payload.enabled,
    )
    db.add(rule)
    db.commit()
    db.refresh(rule)
    return {"id": rule.id, "rules": dataset_service.get_rules_dicts(db, ds.id)}


@router.delete("/datasets/{dataset_id}/rules/{rule_id}", tags=["Data Quality"])
def delete_validation_rule(dataset_id: str, rule_id: str, db: Session = Depends(get_db)):
    _get_dataset_or_404(db, dataset_id)
    deleted = db.query(ValidationRule).filter(ValidationRule.id == rule_id, ValidationRule.dataset_id == dataset_id).delete()
    if not deleted:
        raise HTTPException(status_code=404, detail="Validation rule not found.")
    db.commit()
    return {"rules": dataset_service.get_rules_dicts(db, dataset_id)}


@router.post("/datasets/{dataset_id}/quality-check", tags=["Data Quality"])
def run_quality_check(
    dataset_id: str,
    payload: Optional[QualityCheckRequest] = None,
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    ver = payload.version if payload else (ds.current_version or "original")
    return dataset_service.compute_and_store_quality(db, ds, ver)


@router.post("/datasets/{dataset_id}/anomaly-detection", tags=["Anomaly Detection"])
def run_anomalies(
    dataset_id: str,
    payload: AnomalyDetectionRequest,
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        return dataset_service.compute_and_store_anomalies(
            db,
            ds,
            version=payload.version,
            algorithm=payload.algorithm,
            contamination=payload.contamination,
            feature_columns=payload.feature_columns,
            random_seed=payload.random_seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/anomalies/download", tags=["Anomaly Detection"])
def download_flagged_anomalies(dataset_id: str, db: Session = Depends(get_db)):
    _get_dataset_or_404(db, dataset_id)
    anom = (
        db.query(AnomalyResult)
        .filter(AnomalyResult.dataset_id == dataset_id)
        .order_by(AnomalyResult.created_at.desc())
        .first()
    )
    if not anom or not anom.flagged_csv_path or not Path(anom.flagged_csv_path).exists():
        raise HTTPException(status_code=404, detail="No anomaly detection results available to download.")
    safe_p = safe_resolve_within(settings.processed_dir, Path(anom.flagged_csv_path))
    return FileResponse(path=str(safe_p), media_type="text/csv", filename=f"anomalies_{dataset_id[:8]}.csv")


@router.post("/datasets/{dataset_id}/train-model", tags=["Machine Learning"])
def train_model_endpoint(
    dataset_id: str,
    payload: TrainModelRequest,
    background_tasks: BackgroundTasks,
    async_mode: bool = Query(False),
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    if async_mode:
        job = dataset_service.create_job(db, ds.id, "train_model", "Training queued")

        def _bg_train(job_id: str):
            bg_db = SessionLocal()
            try:
                j = bg_db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
                j.status = "Processing"
                j.progress_message = "Running preprocessing pipelines and cross-model training..."
                bg_db.commit()
                bg_ds = bg_db.query(Dataset).filter(Dataset.id == dataset_id).first()
                res = dataset_service.train_and_store_models(
                    bg_db,
                    bg_ds,
                    version=payload.version,
                    target_column=payload.target_column,
                    task_type=payload.task_type or "auto",
                    feature_columns=payload.feature_columns,
                    excluded_columns=payload.excluded_columns,
                    test_size=payload.test_size,
                    random_seed=payload.random_seed,
                    selection_metric=payload.selection_metric,
                    algorithms=payload.algorithms,
                )
                j.status = "Completed"
                j.progress_message = f"Completed. Best model: {res['best_model_name']}"
                j.result_json = res
                bg_db.commit()
            except Exception as exc:
                j = bg_db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
                if j:
                    j.status = "Failed"
                    j.error_message = str(exc)
                    j.progress_message = "Training failed"
                    bg_db.commit()
            finally:
                bg_db.close()

        background_tasks.add_task(_bg_train, job.id)
        return {"job_id": job.id, "status": job.status, "progress_message": job.progress_message}

    try:
        return dataset_service.train_and_store_models(
            db,
            ds,
            version=payload.version,
            target_column=payload.target_column,
            task_type=payload.task_type or "auto",
            feature_columns=payload.feature_columns,
            excluded_columns=payload.excluded_columns,
            test_size=payload.test_size,
            random_seed=payload.random_seed,
            selection_metric=payload.selection_metric,
            algorithms=payload.algorithms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}", tags=["System"])
def get_job_status(job_id: str, db: Session = Depends(get_db)):
    job = db.query(BackgroundJob).filter(BackgroundJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "job_id": job.id,
        "dataset_id": job.dataset_id,
        "job_type": job.job_type,
        "status": job.status,
        "progress_message": job.progress_message,
        "result": job.result_json,
        "error_message": job.error_message,
    }


@router.post("/datasets/{dataset_id}/predict", tags=["Machine Learning"])
def predict_endpoint(dataset_id: str, payload: PredictRequest, db: Session = Depends(get_db)):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        return dataset_service.predict_with_run(
            db,
            ds,
            training_run_id=payload.training_run_id,
            model_name=payload.model_name,
            records=payload.records,
            row_indices=payload.row_indices,
            version=payload.version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/explain", tags=["Explainable AI"])
def explain_endpoint(dataset_id: str, payload: ExplainRequest, db: Session = Depends(get_db)):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        return dataset_service.explain_record_with_run(
            db,
            ds,
            row_index=payload.row_index,
            training_run_id=payload.training_run_id,
            model_name=payload.model_name,
            version=payload.version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/clean", tags=["Data Cleaning"])
def clean_dataset_endpoint(dataset_id: str, payload: CleaningOperationRequest, db: Session = Depends(get_db)):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        return dataset_service.preview_or_execute_cleaning(
            db,
            ds,
            operation_type=payload.operation_type,
            column_name=payload.column_name,
            params=payload.params,
            preview_only=payload.preview_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/clean/undo", tags=["Data Cleaning"])
def undo_cleaning_endpoint(dataset_id: str, db: Session = Depends(get_db)):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        return dataset_service.undo_last_cleaning_step(db, ds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/history", tags=["Data Cleaning"])
def get_cleaning_history(dataset_id: str, db: Session = Depends(get_db)):
    _get_dataset_or_404(db, dataset_id)
    ops = (
        db.query(CleaningOperation)
        .filter(CleaningOperation.dataset_id == dataset_id)
        .order_by(CleaningOperation.step_order.desc())
        .all()
    )
    return {
        "history": [
            {
                "id": op.id,
                "step_order": op.step_order,
                "operation_type": op.operation_type,
                "column_name": op.column_name,
                "params": op.params_json,
                "previous_summary": op.previous_summary,
                "new_summary": op.new_summary,
                "affected_rows": op.affected_rows,
                "reverted": op.reverted,
                "created_at": op.created_at.isoformat() if op.created_at else None,
            }
            for op in ops
        ]
    }


@router.get("/datasets/{dataset_id}/comparison", tags=["Comparison"])
def get_comparison_endpoint(
    dataset_id: str,
    target_column: Optional[str] = None,
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        return dataset_service.get_before_after_comparison(db, ds, target_column=target_column)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets/{dataset_id}/report", tags=["Reports"])
def generate_and_download_report(
    dataset_id: str,
    format: str = Query("pdf", pattern="^(pdf|csv|xlsx)$"),
    db: Session = Depends(get_db),
):
    ds = _get_dataset_or_404(db, dataset_id)
    try:
        rep = dataset_service.build_and_store_report(db, ds, report_format=format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    safe_p = safe_resolve_within(settings.reports_dir, Path(rep.file_path))
    media_types = {
        "pdf": "application/pdf",
        "csv": "text/csv",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
    return FileResponse(
        path=str(safe_p),
        media_type=media_types[format],
        filename=f"DataGuard_AI_{Path(ds.original_filename).stem}_Report.{format}",
    )


@router.get("/settings", tags=["System"])
def get_workspace_settings(db: Session = Depends(get_db)):
    ws = dataset_service.get_or_create_settings(db)
    return {
        "theme": ws.theme,
        "max_upload_mb": ws.max_upload_mb,
        "default_contamination": ws.default_contamination,
        "default_random_seed": ws.default_random_seed,
    }


@router.put("/settings", tags=["System"])
def update_workspace_settings(payload: SettingsUpdateRequest, db: Session = Depends(get_db)):
    ws = dataset_service.get_or_create_settings(db)
    if payload.theme is not None:
        ws.theme = payload.theme
    if payload.max_upload_mb is not None:
        ws.max_upload_mb = payload.max_upload_mb
    if payload.default_contamination is not None:
        ws.default_contamination = payload.default_contamination
    if payload.default_random_seed is not None:
        ws.default_random_seed = payload.default_random_seed
    db.commit()
    db.refresh(ws)
    return {
        "theme": ws.theme,
        "max_upload_mb": ws.max_upload_mb,
        "default_contamination": ws.default_contamination,
        "default_random_seed": ws.default_random_seed,
    }
