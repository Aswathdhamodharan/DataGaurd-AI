# DataGuard AI

**Intelligent Data Quality Monitoring, Anomaly Detection, and Predictive Risk Intelligence Platform**

---

## 1. Project Overview

DataGuard AI is an end-to-end Data Science and Machine Learning governance platform built to evaluate dataset integrity before analytical models reach production. Users upload CSV or Excel datasets (or load clearly labeled synthetic benchmark datasets) and immediately execute automated profiling, rule-based quality validation, unsupervised anomaly isolation, supervised risk prediction, SHAP explainability, interactive non-destructive cleaning, and controlled before-and-after impact experiments.

All computations—data profiling, validation rules, Isolation Forest / Local Outlier Factor scoring, Scikit-learn model training, SHAP explanations, and ReportLab PDF generation—run locally inside the Python FastAPI backend without sending customer data to external AI services.

---

## 2. Business Problem & Proposed Solution

### Business Problem
Organizations frequently train risk and forecasting models directly on raw operational exports containing silent defects: duplicate records, negative monetary/age values, mixed-case categories, unparseable dates, missing values, and post-outcome target leakage. Even when data is cleaned, teams rarely verify *quantitatively* whether cleaning improved or degraded downstream model performance.

### Proposed Solution
DataGuard AI unifies:
1. **Automated Profiling & Transparent Quality Scoring (0–100)**: Evaluates Completeness (30%), Uniqueness (20%), Validity (30%), and Consistency (20%) with exact mathematical numerators and denominators.
2. **Configurable Data Quality Engine**: Checks 11 issue categories (missing values, duplicates, invalid types, prohibited negatives, invalid dates, unexpected categories, inconsistent formatting, out-of-range values, constant columns, high-cardinality columns, and cross-column inconsistencies).
3. **Unsupervised Anomaly Detection**: Trains Isolation Forest and Local Outlier Factor pipelines to score unusual multi-feature observations and surface z-score contributing features, while explicitly distinguishing statistical anomalies from confirmed fraud or errors.
4. **Leakage-Safe Supervised Risk Modeling**: Trains Logistic Regression, Random Forest, Decision Tree, and Gradient Boosting (or Regression equivalents) inside Scikit-learn `Pipeline` + `ColumnTransformer` objects with stratified train/test splits and reproducible random seeds.
5. **Explainable AI (SHAP)**: Uses `TreeExplainer` and `LinearExplainer` (with Permutation Importance fallback) to explain both global feature importance and individual record predictions.
6. **Non-Destructive Cleaning & Controlled Before/After Experiments**: Always preserves the original file, previews exact affected row counts before applying any transformation, supports step-by-step undo, and evaluates Before vs. After ML performance using identical features and identical train/test split indices.

---

## 3. System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                         React 19 + Vite Frontend                        │
│   Tailwind CSS · Recharts · 11-Module Workspace · Dark/Light Theme      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ HTTP /api/* (Multipart, JSON, Blob)
┌────────────────────────────────────▼────────────────────────────────────┐
│                    Express Gateway Server (Port 3000)                   │
│   Serves Vite/dist SPA · Supervises FastAPI Process · Proxies /api/*    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ 127.0.0.1:8000
┌────────────────────────────────────▼────────────────────────────────────┐
│                     Python FastAPI Backend (Port 8000)                  │
│  ┌──────────────┐  ┌──────────────────┐  ┌───────────────────────────┐  │
│  │ Profiling &  │  │ Isolation Forest │  │ Supervised ML Pipelines   │  │
│  │ Quality Rules│  │ & LOF Engine     │  │ + SHAP Explainability     │  │
│  └──────────────┘  └──────────────────┘  └───────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │ SQLAlchemy ORM (SQLite WAL) + File Storage (Original/Cleaned/PDF) │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Technology Stack

- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS v4, Recharts, Lucide Icons
- **Backend API**: Python 3.11, FastAPI, Pydantic v2, Uvicorn
- **Data & ML**: Pandas, NumPy, Scikit-learn, SHAP, Joblib, OpenPyXL
- **Database**: SQLite (WAL mode) + SQLAlchemy ORM
- **Reporting**: ReportLab (PDF), OpenPyXL (multi-sheet XLSX), CSV
- **Testing**: Pytest + FastAPI `TestClient` + HTTPX

---

## 5. Installation & Local Setup

### Prerequisites
- Node.js 20+ (tested on Node 22)
- Python 3.11+

### 1. Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

### 2. Backend Setup
```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

To start the FastAPI backend standalone (Swagger docs at `http://127.0.0.1:8000/api/docs`):
```bash
cd backend
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Frontend & Full-Stack Gateway Setup
```bash
npm install
npm run dev
```
`npm run dev` runs `server.ts` on `http://localhost:3000`, automatically supervises the Python FastAPI backend if it isn't already running, proxies `/api/*` requests, and serves the Vite React application.

### 4. Production Build & Docker Deployment
```bash
npm run build
NODE_ENV=production npm start
```
Or using Docker Compose:
```bash
docker compose up --build
```

---

## 6. REST API Endpoints

Full interactive OpenAPI / Swagger documentation is available at `/api/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/datasets/upload` | Upload & validate CSV/XLSX dataset |
| `POST` | `/api/datasets/load-sample/{sample_key}` | Load synthetic benchmark dataset |
| `GET` | `/api/datasets` | List all registered datasets |
| `GET` | `/api/datasets/{dataset_id}` | Retrieve dataset metadata, profile, quality, anomaly & ML state |
| `GET` | `/api/datasets/{dataset_id}/preview` | Paginated, searchable, filterable, sortable table preview |
| `GET` | `/api/datasets/{dataset_id}/download` | Download original or cleaned CSV/XLSX |
| `POST` | `/api/datasets/{dataset_id}/profile` | Compute automated dataset profile & correlation matrix |
| `POST` | `/api/datasets/{dataset_id}/quality-check` | Run 11-category quality engine & compute weighted score |
| `GET/POST/DELETE` | `/api/datasets/{dataset_id}/rules` | Manage custom validation rules |
| `POST` | `/api/datasets/{dataset_id}/anomaly-detection` | Run Isolation Forest or Local Outlier Factor |
| `POST` | `/api/datasets/{dataset_id}/train-model` | Train & compare supervised models (sync or async job) |
| `GET` | `/api/jobs/{job_id}` | Poll background ML training job status |
| `POST` | `/api/datasets/{dataset_id}/predict` | Score rows or custom records with trained pipeline |
| `POST` | `/api/datasets/{dataset_id}/explain` | Compute SHAP / permutation explanation for a single record |
| `POST` | `/api/datasets/{dataset_id}/clean` | Preview or execute cleaning operation (preserves original) |
| `POST` | `/api/datasets/{dataset_id}/clean/undo` | Undo last cleaning transformation |
| `GET` | `/api/datasets/{dataset_id}/history` | Retrieve cleaning audit trail |
| `GET` | `/api/datasets/{dataset_id}/comparison` | Run controlled Before & After quality + ML experiment |
| `GET` | `/api/datasets/{dataset_id}/report` | Generate & download PDF, XLSX, or CSV report |

---

## 7. Sample Datasets

All three included benchmark datasets in `sample_data/` are **explicitly labeled synthetic datasets** generated reproducibly with fixed NumPy seeds (`42`, `101`, `202`):
1. **Customer Loan Risk (`customer_loan_risk.csv`)**: Target `loan_default` (binary). Seeded with missing income/credit scores, duplicate rows, negative ages/incomes, malformed dates, mixed-case housing labels, and multi-feature credit outliers.
2. **Retail Transactions (`retail_transactions.csv`)**: Target `high_risk_transaction` (binary). Seeded with negative quantities, >100% discounts, malformed order dates, and extreme order anomalies.
3. **Customer Churn (`customer_churn.csv`)**: Target `churned` (binary). Seeded with missing `total_charges`, negative tenure, cross-column billing inconsistencies, and duplicate customer records.

---

## 8. Key Machine Learning Engineering Decisions

- **Pipeline Encapsulation**: All missing-value imputation, standard scaling, and one-hot encoding live inside `sklearn.pipeline.Pipeline` fit strictly on `X_train` to prevent train-test data leakage.
- **Target & Identifier Leakage Guard**: Identifier-like columns (`*_id`) and datetime strings are excluded from default modeling features, and features with $|r| \ge 0.95$ against the target trigger explicit leakage warnings.
- **Fair Before/After Evaluation**: Before/After comparisons pass the exact `train_indices` and `test_indices` from the original dataset into the cleaned evaluation so performance changes reflect data quality changes rather than lucky random splits.
- **Metric Selection Beyond Accuracy**: Classifiers support selection by F1-Score, ROC-AUC, Recall, Precision, or Accuracy; regressors support R², RMSE, or MAE.
- **Epistemic Clarity**: SHAP values explain *model feature contributions* for a prediction; they are explicitly distinguished from dataset correlation and real-world causal proof.

---

## 9. Running Automated Tests

Run the backend Pytest suite (validates upload rules, profiling, quality engine, Isolation Forest, supervised ML, SHAP, cleaning/undo, before/after comparison, and PDF/XLSX/CSV reports):

```bash
backend/.venv/bin/pytest backend/tests/test_dataguard.py -v
```

Run frontend TypeScript lint and production build checks:

```bash
npm run lint
npm run build
```

---

## 10. Limitations & Future Enhancements

### Current Limitations
- Single-node SQLite storage is optimized for local/single-tenant analytical workloads rather than distributed multi-terabyte data lakes.
- Very high-cardinality free-text columns (>30 unique levels) are excluded from one-hot encoding in tabular models.

### Future Enhancements
- Support for PostgreSQL/Parquet connectors and scheduled drift monitoring alerts.
- Support for NLP embeddings on high-cardinality text fields and multi-class SHAP summary beeswarm plots.
