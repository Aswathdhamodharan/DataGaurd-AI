import math
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd


ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


class FileValidationError(ValueError):
    """Raised when an uploaded or referenced dataset file fails validation."""


def safe_resolve_within(base_dir: Path, target_path: Path) -> Path:
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    if resolved_target != resolved_base and not str(resolved_target).startswith(str(resolved_base) + "/"):
        raise FileValidationError("Access denied: path resolves outside permitted storage directory.")
    return resolved_target


def sanitize_filename(filename: str) -> str:
    clean = Path(filename).name.strip().replace(" ", "_")
    allowed = [c for c in clean if c.isalnum() or c in {".", "_", "-"}]
    result = "".join(allowed)
    return result or "dataset.csv"


def load_dataframe_from_path(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileValidationError("Dataset file not found on disk.")
    if file_path.stat().st_size == 0:
        raise FileValidationError("Uploaded file is empty (0 bytes).")

    ext = file_path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(f"Unsupported file type '{ext}'. Allowed formats: CSV, XLSX, XLS.")

    try:
        if ext == ".csv":
            df = pd.read_csv(file_path, keep_default_na=True)
        else:
            df = pd.read_excel(file_path, engine="openpyxl" if ext == ".xlsx" else None)
    except Exception as exc:
        raise FileValidationError(f"Unable to parse dataset file (file may be corrupted or malformed): {exc}") from exc

    if df.empty and len(df.columns) == 0:
        raise FileValidationError("Dataset contains no columns or rows.")
    if len(df) == 0:
        raise FileValidationError("Dataset contains column headers but 0 data rows.")

    # Check duplicate column names (pandas appends .1/.2 when reading CSV, inspect raw header for CSV)
    if ext == ".csv":
        try:
            raw_cols = pd.read_csv(file_path, nrows=0).columns.tolist()
            # If pandas mangled duplicates or raw columns repeat
            raw_header_line = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            parsed_headers = [h.strip().strip('"').strip("'") for h in raw_header_line.split(",")]
            if len(parsed_headers) != len(set(parsed_headers)):
                dupes = sorted({h for h in parsed_headers if parsed_headers.count(h) > 1})
                raise FileValidationError(f"Duplicate column names detected: {', '.join(dupes)}")
            _ = raw_cols
        except FileValidationError:
            raise
        except Exception:
            pass

    if len(df.columns) != len(set(df.columns)):
        raise FileValidationError("Duplicate column names detected in dataset.")

    # Strip trailing/leading whitespace on column names cleanly
    df.columns = [str(c).strip() for c in df.columns]
    if len(df.columns) != len(set(df.columns)):
        raise FileValidationError("Duplicate column names detected after trimming whitespace.")

    return df


def to_json_safe(value: Any) -> Any:
    """Recursively convert numpy/pandas/NaN values into strict JSON-serializable Python types."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    if isinstance(value, (pd.Timestamp,)):
        if pd.isna(value):
            return None
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if pd.isna(value):
        return None
    return value


def dataframe_records_safe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records = df.to_dict(orient="records")
    return [to_json_safe(rec) for rec in records]
