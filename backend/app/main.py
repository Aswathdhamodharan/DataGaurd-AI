from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.api.routes import router as api_router
from app.core.config import settings
from app.core.logging_config import logger
from app.database.session import SessionLocal, init_db
from app.services.dataset_service import seed_initial_sample_dataset


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_directories()
    init_db()
    db = SessionLocal()
    try:
        seed_initial_sample_dataset(db)
    finally:
        db.close()
    logger.info("DataGuard AI backend initialized.")
    yield


app = FastAPI(
    title="DataGuard AI API",
    description="Intelligent Data Quality Monitoring, Anomaly Detection and Predictive Risk Intelligence Platform",
    version=settings.APP_VERSION,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled server exception: %s", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "Internal server error occurred while processing request."})


app.include_router(api_router)
