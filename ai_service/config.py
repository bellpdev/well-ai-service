"""Environment configuration, resolved relative to the project root."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / '.env', override=False)


@dataclass(frozen=True)
class Settings:
    sensor_api_url: str = os.getenv('SENSOR_API_URL', 'http://127.0.0.1:8000/api').rstrip('/')
    sensor_api_token: str = os.getenv('SENSOR_API_TOKEN', '')
    ai_api_key: str = os.getenv('AI_API_KEY', '')
    database_path: Path = Path(os.getenv('AI_DATABASE_PATH', str(ROOT / 'data' / 'predictions.sqlite3'))).expanduser().resolve()
    model_threads: int = int(os.getenv('AI_MODEL_THREADS', '2'))
    request_timeout: float = float(os.getenv('SENSOR_TIMEOUT_SECONDS', '10'))
    max_retries: int = int(os.getenv('SENSOR_RETRIES', '2'))
    # APScheduler is intentionally run as a separate process, not inside each FastAPI worker.
    scheduler_interval: int = int(os.getenv('SCHEDULER_INTERVAL_SECONDS', '60'))
    scheduler_run_on_startup: bool = os.getenv('SCHEDULER_RUN_ON_STARTUP', 'true').strip().lower() in ('1', 'true', 'yes', 'on')
    sync_lock_timeout: float = float(os.getenv('SYNC_LOCK_TIMEOUT_SECONDS', '15'))
    latest_concurrency: int = int(os.getenv('LATEST_FETCH_CONCURRENCY', '5'))
    poll_limit: int = int(os.getenv('POLL_PAGE_LIMIT', '100'))
    poll_max_pages: int = int(os.getenv('POLL_MAX_PAGES', '5'))
    well_ids: str = os.getenv('AI_WELL_IDS', '')
    cors_origins: str = os.getenv('AI_CORS_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000')

    @property
    def allowed_origins(self) -> list[str]:
        return [x.strip() for x in self.cors_origins.split(',') if x.strip()]

    @property
    def selected_wells(self) -> list[int]:
        return [int(v.strip()) for v in self.well_ids.split(',') if v.strip()]

    def validate(self) -> None:
        if not self.sensor_api_url.startswith(('http://', 'https://')):
            raise ValueError('SENSOR_API_URL must start with http:// or https://')
        if not 1 <= self.poll_limit <= 500:
            raise ValueError('POLL_PAGE_LIMIT must be between 1 and 500')
        if not 1 <= self.poll_max_pages <= 100:
            raise ValueError('POLL_MAX_PAGES must be between 1 and 100')
        if self.model_threads < 1 or self.scheduler_interval < 1 or self.request_timeout <= 0:
            raise ValueError('Model threads, scheduler interval and HTTP timeout must be positive')
        if self.sync_lock_timeout < 0 or not 1 <= self.latest_concurrency <= 20:
            raise ValueError('SYNC_LOCK_TIMEOUT_SECONDS >= 0 and LATEST_FETCH_CONCURRENCY between 1 and 20 required')
        if not 0 <= self.max_retries <= 5:
            raise ValueError('SENSOR_RETRIES must be between 0 and 5')
        if any(w <= 0 for w in self.selected_wells):
            raise ValueError('AI_WELL_IDS must contain only positive integer IDs')
