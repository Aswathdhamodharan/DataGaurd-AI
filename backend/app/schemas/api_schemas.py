from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ValidationRuleCreate(BaseModel):
    column_name: str = Field(..., min_length=1, max_length=200)
    rule_type: Literal[
        "non_negative",
        "range",
        "allowed_values",
        "date_format",
        "regex_format",
        "not_null",
        "unique",
    ]
    params: Dict[str, Any] = Field(default_factory=dict)
    severity: Literal["Critical", "High", "Medium", "Low"] = "High"
    description: Optional[str] = None
    enabled: bool = True


class QualityCheckRequest(BaseModel):
    version: Literal["original", "cleaned"] = "original"
    auto_infer_rules: bool = True


class AnomalyDetectionRequest(BaseModel):
    version: Literal["original", "cleaned"] = "original"
    algorithm: Literal["isolation_forest", "lof"] = "isolation_forest"
    contamination: float = Field(default=0.05, gt=0.001, lt=0.5)
    feature_columns: Optional[List[str]] = None
    random_seed: int = 42


class TrainModelRequest(BaseModel):
    version: Literal["original", "cleaned"] = "original"
    target_column: str = Field(..., min_length=1)
    task_type: Optional[Literal["auto", "binary_classification", "multiclass_classification", "regression"]] = "auto"
    feature_columns: Optional[List[str]] = None
    excluded_columns: List[str] = Field(default_factory=list)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    random_seed: int = 42
    selection_metric: str = "auto"
    algorithms: Optional[List[str]] = None


class PredictRequest(BaseModel):
    training_run_id: Optional[str] = None
    model_name: Optional[str] = None
    records: Optional[List[Dict[str, Any]]] = None
    row_indices: Optional[List[int]] = None
    version: Literal["original", "cleaned"] = "original"


class ExplainRequest(BaseModel):
    training_run_id: Optional[str] = None
    model_name: Optional[str] = None
    row_index: int = Field(..., ge=0)
    version: Literal["original", "cleaned"] = "original"


class CleaningOperationRequest(BaseModel):
    operation_type: Literal[
        "remove_duplicates",
        "impute_numeric",
        "impute_categorical",
        "standardize_text",
        "cast_type",
        "range_filter",
        "handle_outliers",
        "rename_column",
    ]
    column_name: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    preview_only: bool = False


class SettingsUpdateRequest(BaseModel):
    theme: Optional[Literal["dark", "light"]] = None
    max_upload_mb: Optional[int] = Field(default=None, ge=1, le=500)
    default_contamination: Optional[float] = Field(default=None, gt=0.001, lt=0.5)
    default_random_seed: Optional[int] = Field(default=None, ge=0, le=999999)
