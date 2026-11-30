import io
import os
import sys
import tempfile
from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Isolate tests from live workspace database and storage
_TEST_TMP_DIR = tempfile.mkdtemp(prefix="dataguard_test_")
os.environ["DATAGUARD_STORAGE_DIR"] = _TEST_TMP_DIR
os.environ["DATAGUARD_DATABASE_URL"] = f"sqlite:///{_TEST_TMP_DIR}/test_dataguard.db"

# Ensure backend/ is importable
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402
from app.database.session import init_db  # noqa: E402


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def test_health_and_sample_seeding(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    ds_res = client.get("/api/datasets")
    assert ds_res.status_code == 200
    datasets = ds_res.json()["datasets"]
    assert len(datasets) >= 1


def test_file_validation_errors(client: TestClient):
    # Empty file
    res = client.post("/api/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert res.status_code == 400

    # Unsupported extension
    res = client.post("/api/datasets/upload", files={"file": ("bad.txt", b"a,b\n1,2", "text/plain")})
    assert res.status_code == 400

    # Duplicate column names
    res = client.post("/api/datasets/upload", files={"file": ("dupe_cols.csv", b"age,age,income\n25,26,50000", "text/csv")})
    assert res.status_code == 400

    # Headers only (0 rows)
    res = client.post("/api/datasets/upload", files={"file": ("headers_only.csv", b"age,income\n", "text/csv")})
    assert res.status_code == 400


def test_excel_upload_and_end_to_end_pipeline(client: TestClient):
    # Create synthetic mixed-type dataset in Excel (.xlsx)
    df = pd.DataFrame({
        "record_id": [f"R-{i}" for i in range(60)],
        "age": [25 + (i % 40) if i != 5 else -12 for i in range(60)],
        "income": [40000 + i * 950 if i % 10 != 0 else None for i in range(60)],
        "category": ["Gold" if i % 2 == 0 else ("silver" if i == 3 else "Silver") for i in range(60)],
        "high_card_notes": [f"note_unique_token_{i}" for i in range(60)],
        "signup_date": ["invalid_date" if i == 7 else f"2025-01-{(i % 28) + 1:02d}" for i in range(60)],
        "risk_flag": [1 if (i % 3 == 0 or i > 42) else 0 for i in range(60)],
    })
    # Add 2 exact duplicates
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)

    up_res = client.post(
        "/api/datasets/upload",
        files={"file": ("test_mixed.xlsx", buf.read(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        data={"name": "Test Mixed Excel"},
    )
    assert up_res.status_code == 200, up_res.text
    dataset_id = up_res.json()["id"]

    # Preview pagination & search
    prev = client.get(f"/api/datasets/{dataset_id}/preview?page=1&page_size=10&search=Gold")
    assert prev.status_code == 200
    assert prev.json()["filtered_rows"] > 0

    # Profile
    prof = client.post(f"/api/datasets/{dataset_id}/profile")
    assert prof.status_code == 200
    assert prof.json()["overview"]["duplicate_rows"] == 2

    # Custom Validation Rule + Quality Check
    rule_res = client.post(
        f"/api/datasets/{dataset_id}/rules",
        json={"column_name": "income", "rule_type": "range", "params": {"min": 10000, "max": 250000}, "severity": "High"},
    )
    assert rule_res.status_code == 200

    qual = client.post(f"/api/datasets/{dataset_id}/quality-check", json={"version": "original"})
    assert qual.status_code == 200
    q_data = qual.json()
    assert 0 <= q_data["scores"]["overall_score"] <= 100
    assert q_data["total_issues"] >= 3

    # Anomaly Detection (Isolation Forest)
    anom = client.post(
        f"/api/datasets/{dataset_id}/anomaly-detection",
        json={"version": "original", "algorithm": "isolation_forest", "contamination": 0.08},
    )
    assert anom.status_code == 200
    assert anom.json()["anomaly_count"] >= 1

    # Supervised ML Training
    train_res = client.post(
        f"/api/datasets/{dataset_id}/train-model",
        json={"version": "original", "target_column": "risk_flag", "test_size": 0.25, "random_seed": 42},
    )
    assert train_res.status_code == 200, train_res.text
    ml_data = train_res.json()
    assert ml_data["task_type"] == "binary_classification"
    assert len(ml_data["models"]) >= 3

    # Prediction
    pred_res = client.post(
        f"/api/datasets/{dataset_id}/predict",
        json={"row_indices": [0, 1, 2], "version": "original"},
    )
    assert pred_res.status_code == 200
    assert len(pred_res.json()["predictions"]) == 3

    # Explainable AI (SHAP)
    exp_res = client.post(
        f"/api/datasets/{dataset_id}/explain",
        json={"row_index": 0, "version": "original"},
    )
    assert exp_res.status_code == 200
    assert len(exp_res.json()["contributions"]) >= 1
    assert "narrative_explanation" in exp_res.json()

    # Interactive Cleaning Preview -> Apply -> Undo -> Reapply
    preview_clean = client.post(
        f"/api/datasets/{dataset_id}/clean",
        json={"operation_type": "remove_duplicates", "preview_only": True},
    )
    assert preview_clean.status_code == 200
    assert preview_clean.json()["affected_rows"] == 2

    apply_clean = client.post(
        f"/api/datasets/{dataset_id}/clean",
        json={"operation_type": "remove_duplicates", "preview_only": False},
    )
    assert apply_clean.status_code == 200
    assert apply_clean.json()["rows_after"] == 60

    apply_impute = client.post(
        f"/api/datasets/{dataset_id}/clean",
        json={"operation_type": "impute_numeric", "column_name": "income", "params": {"strategy": "median"}, "preview_only": False},
    )
    assert apply_impute.status_code == 200

    # Undo & check history
    hist = client.get(f"/api/datasets/{dataset_id}/history")
    assert hist.status_code == 200
    assert len(hist.json()["history"]) == 2

    # Before/After Comparison
    comp = client.get(f"/api/datasets/{dataset_id}/comparison?target_column=risk_flag")
    assert comp.status_code == 200
    assert comp.json()["quality_comparison"]["deltas"]["uniqueness_score"] > 0
    assert comp.json()["ml_comparison"] is not None

    # Reports (PDF, XLSX, CSV)
    for fmt in ("pdf", "xlsx", "csv"):
        rep = client.get(f"/api/datasets/{dataset_id}/report?format={fmt}")
        assert rep.status_code == 200
        assert len(rep.content) > 100


def test_small_dataset_and_missing_target(client: TestClient):
    csv_bytes = b"x,y,target\n1,2,\n3,4,\n5,6,1\n"
    up = client.post("/api/datasets/upload", files={"file": ("tiny.csv", csv_bytes, "text/csv")})
    assert up.status_code == 200
    ds_id = up.json()["id"]

    # Training should fail gracefully with 400 instead of crashing
    tr = client.post(f"/api/datasets/{ds_id}/train-model", json={"target_column": "target"})
    assert tr.status_code == 400
