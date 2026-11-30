import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship
from app.database.session import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class WorkspaceSession(Base):
    __tablename__ = "workspace_sessions"

    id = Column(String(36), primary_key=True, default=new_uuid)
    session_name = Column(String(120), nullable=False, default="Local Workspace")
    theme = Column(String(20), nullable=False, default="dark")
    max_upload_mb = Column(Integer, nullable=False, default=50)
    default_contamination = Column(Float, nullable=False, default=0.05)
    default_random_seed = Column(Integer, nullable=False, default=42)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, default=new_uuid)
    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    original_filename = Column(String(255), nullable=False)
    file_format = Column(String(20), nullable=False)
    original_path = Column(String(500), nullable=False)
    cleaned_path = Column(String(500), nullable=True)
    row_count = Column(Integer, nullable=False, default=0)
    col_count = Column(Integer, nullable=False, default=0)
    cleaned_row_count = Column(Integer, nullable=True)
    cleaned_col_count = Column(Integer, nullable=True)
    file_size_bytes = Column(Integer, nullable=False, default=0)
    columns_meta_json = Column(JSON, nullable=False, default=list)
    is_sample = Column(Boolean, nullable=False, default=False)
    is_synthetic = Column(Boolean, nullable=False, default=False)
    source_origin = Column(String(300), nullable=True)
    recommended_target = Column(String(120), nullable=True)
    current_version = Column(String(20), nullable=False, default="original")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    profiles = relationship("DatasetProfile", back_populates="dataset", cascade="all, delete-orphan")
    validation_rules = relationship("ValidationRule", back_populates="dataset", cascade="all, delete-orphan")
    quality_issues = relationship("DataQualityIssue", back_populates="dataset", cascade="all, delete-orphan")
    quality_scores = relationship("QualityScoreRecord", back_populates="dataset", cascade="all, delete-orphan")
    anomaly_results = relationship("AnomalyResult", back_populates="dataset", cascade="all, delete-orphan")
    training_runs = relationship("ModelTrainingRun", back_populates="dataset", cascade="all, delete-orphan")
    cleaning_operations = relationship("CleaningOperation", back_populates="dataset", cascade="all, delete-orphan")
    reports = relationship("GeneratedReport", back_populates="dataset", cascade="all, delete-orphan")
    jobs = relationship("BackgroundJob", back_populates="dataset", cascade="all, delete-orphan")


class DatasetProfile(Base):
    __tablename__ = "dataset_profiles"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version = Column(String(20), nullable=False, default="original")
    profile_json = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="profiles")

    __table_args__ = (Index("ix_profile_dataset_version", "dataset_id", "version"),)


class ValidationRule(Base):
    __tablename__ = "validation_rules"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    column_name = Column(String(200), nullable=False)
    rule_type = Column(String(60), nullable=False)
    params_json = Column(JSON, nullable=False, default=dict)
    severity = Column(String(20), nullable=False, default="High")
    description = Column(Text, nullable=True)
    enabled = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="validation_rules")


class DataQualityIssue(Base):
    __tablename__ = "data_quality_issues"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version = Column(String(20), nullable=False, default="original")
    issue_code = Column(String(40), nullable=False)
    column_name = Column(String(200), nullable=False)
    category = Column(String(120), nullable=False)
    description = Column(Text, nullable=False)
    affected_count = Column(Integer, nullable=False, default=0)
    severity = Column(String(20), nullable=False)
    suggested_correction = Column(Text, nullable=False)
    sample_row_ids_json = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="quality_issues")

    __table_args__ = (Index("ix_quality_issue_dataset_version", "dataset_id", "version"),)


class QualityScoreRecord(Base):
    __tablename__ = "quality_scores"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version = Column(String(20), nullable=False, default="original")
    overall_score = Column(Float, nullable=False)
    completeness_score = Column(Float, nullable=False)
    uniqueness_score = Column(Float, nullable=False)
    validity_score = Column(Float, nullable=False)
    consistency_score = Column(Float, nullable=False)
    formula_breakdown_json = Column(JSON, nullable=False)
    problematic_columns_json = Column(JSON, nullable=False)
    recommendations_json = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="quality_scores")


class AnomalyResult(Base):
    __tablename__ = "anomaly_results"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version = Column(String(20), nullable=False, default="original")
    algorithm = Column(String(50), nullable=False, default="isolation_forest")
    contamination = Column(Float, nullable=False, default=0.05)
    total_analyzed = Column(Integer, nullable=False)
    anomaly_count = Column(Integer, nullable=False)
    anomaly_percentage = Column(Float, nullable=False)
    score_histogram_json = Column(JSON, nullable=False)
    top_anomalies_json = Column(JSON, nullable=False)
    features_used_json = Column(JSON, nullable=False)
    flagged_csv_path = Column(String(500), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="anomaly_results")


class ModelTrainingRun(Base):
    __tablename__ = "model_training_runs"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version = Column(String(20), nullable=False, default="original")
    target_column = Column(String(200), nullable=False)
    task_type = Column(String(50), nullable=False)
    feature_columns_json = Column(JSON, nullable=False)
    excluded_columns_json = Column(JSON, nullable=False, default=list)
    test_size = Column(Float, nullable=False, default=0.2)
    random_seed = Column(Integer, nullable=False, default=42)
    selection_metric = Column(String(50), nullable=False)
    best_model_name = Column(String(120), nullable=True)
    split_indices_json = Column(JSON, nullable=False, default=dict)
    risk_distribution_json = Column(JSON, nullable=False, default=dict)
    leakage_warnings_json = Column(JSON, nullable=False, default=list)
    status = Column(String(30), nullable=False, default="Completed")
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="training_runs")
    evaluations = relationship("ModelEvaluationResult", back_populates="training_run", cascade="all, delete-orphan")


class ModelEvaluationResult(Base):
    __tablename__ = "model_evaluation_results"

    id = Column(String(36), primary_key=True, default=new_uuid)
    training_run_id = Column(String(36), ForeignKey("model_training_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    model_name = Column(String(120), nullable=False)
    is_best = Column(Boolean, nullable=False, default=False)
    metrics_json = Column(JSON, nullable=False)
    feature_importance_json = Column(JSON, nullable=False, default=list)
    shap_summary_json = Column(JSON, nullable=False, default=dict)
    artifact_path = Column(String(500), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    training_run = relationship("ModelTrainingRun", back_populates="evaluations")


class CleaningOperation(Base):
    __tablename__ = "cleaning_operations"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    step_order = Column(Integer, nullable=False)
    operation_type = Column(String(80), nullable=False)
    column_name = Column(String(200), nullable=True)
    params_json = Column(JSON, nullable=False, default=dict)
    previous_summary = Column(Text, nullable=False)
    new_summary = Column(Text, nullable=False)
    affected_rows = Column(Integer, nullable=False, default=0)
    snapshot_path = Column(String(500), nullable=True)
    reverted = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="cleaning_operations")


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    report_format = Column(String(20), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size_bytes = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="reports")


class BackgroundJob(Base):
    __tablename__ = "background_jobs"

    id = Column(String(36), primary_key=True, default=new_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=True, index=True)
    job_type = Column(String(60), nullable=False)
    status = Column(String(30), nullable=False, default="Pending")
    progress_message = Column(String(300), nullable=True)
    result_json = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    dataset = relationship("Dataset", back_populates="jobs")
