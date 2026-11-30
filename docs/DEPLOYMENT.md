# DataGuard AI — Production Deployment Guide

## Environment Variables

Configure via `.env` or container environment variables (never commit secrets):

- `PORT=3000` — Public HTTP port for the Express gateway and UI.
- `BACKEND_PORT=8000` — Internal localhost port for the FastAPI ML service.
- `NODE_ENV=production` — Serves static pre-built `dist/` assets instead of Vite dev middleware.
- `DATAGUARD_DATABASE_URL` — SQLAlchemy connection string (default `sqlite:////app/storage/dataguard.db`).
- `DATAGUARD_STORAGE_DIR` — Persistent directory for uploads, processed files, `.joblib` model artifacts, and reports.
- `DATAGUARD_MAX_UPLOAD_MB` — Maximum allowed upload payload size in megabytes (default `50`).
- `DATAGUARD_CORS_ORIGINS` — Comma-separated allowed origins.

## Container Deployment

```bash
docker compose up --build -d
```

Mount a persistent volume at `/app/storage` so SQLite metadata, uploaded datasets, trained `.joblib` pipelines, and generated reports survive container restarts.
