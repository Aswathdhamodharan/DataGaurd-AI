from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[3]  # project root (dataguard-ai)
BACKEND_DIR = BASE_DIR / "backend"


class Settings(BaseSettings):
    APP_NAME: str = "DataGuard AI"
    APP_VERSION: str = "1.0.0"
    DATAGUARD_ENV: str = "development"
    DATAGUARD_LOG_LEVEL: str = "INFO"

    DATAGUARD_STORAGE_DIR: str = str(BASE_DIR / "storage")
    DATAGUARD_SAMPLE_DIR: str = str(BASE_DIR / "sample_data")
    DATAGUARD_DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'storage' / 'dataguard.db'}"
    DATAGUARD_MAX_UPLOAD_MB: int = 50
    DATAGUARD_CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def storage_path(self) -> Path:
        p = Path(self.DATAGUARD_STORAGE_DIR)
        if not p.is_absolute():
            p = (BACKEND_DIR / p).resolve()
        return p

    @property
    def uploads_dir(self) -> Path:
        return self.storage_path / "uploads"

    @property
    def processed_dir(self) -> Path:
        return self.storage_path / "processed"

    @property
    def models_dir(self) -> Path:
        return self.storage_path / "models"

    @property
    def reports_dir(self) -> Path:
        return self.storage_path / "reports"

    @property
    def sample_dir(self) -> Path:
        p = Path(self.DATAGUARD_SAMPLE_DIR)
        if not p.is_absolute():
            p = (BACKEND_DIR / p).resolve()
        return p

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.DATAGUARD_CORS_ORIGINS.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.DATAGUARD_MAX_UPLOAD_MB) * 1024 * 1024

    def ensure_directories(self) -> None:
        for d in [
            self.storage_path,
            self.uploads_dir,
            self.processed_dir,
            self.models_dir,
            self.reports_dir,
            self.sample_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
