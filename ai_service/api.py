"""FastAPI application factory with clean lifespan and optional API-key security."""
from __future__ import annotations

import asyncio
import logging
import hmac
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import Settings
from .inference import InvalidSensorRecord, ONNXPredictor, feature_matrix
from .pipeline import SyncPipeline
from .sensor_client import SensorAPIError, SensorClient
from .storage import PredictionStore

logger = logging.getLogger(__name__)
Mode = Literal['drilling', 'casing_trip']


class PredictionInput(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1, max_length=500)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.validate()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = ONNXPredictor(threads=settings.model_threads)
        app.state.store = PredictionStore(settings.database_path)
        app.state.client = SensorClient(settings.sensor_api_url, settings.sensor_api_token,
                                        settings.request_timeout, settings.max_retries)
        app.state.pipeline = SyncPipeline(app.state.client, app.state.predictor, app.state.store, settings)
        try:
            yield
        finally:
            await app.state.client.close()

    app = FastAPI(title='Drilling AI Service — Simulator Integration', version='3.0.0',
                  description='ONNX drilling/casing classifier connected to Laravel sensor stream with durable cursors.',
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins,
                       allow_credentials=False, allow_methods=['GET', 'POST'],
                       allow_headers=['Accept', 'Content-Type', 'X-API-Key'])

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.ai_api_key and (not x_api_key or not hmac.compare_digest(x_api_key, settings.ai_api_key)):
            raise HTTPException(status_code=401, detail='Invalid or missing X-API-Key')

    def service(request: Request) -> SyncPipeline:
        return request.app.state.pipeline

    def store(request: Request) -> PredictionStore:
        return request.app.state.store

    @app.exception_handler(SensorAPIError)
    async def simulator_error_handler(request: Request, exc: SensorAPIError):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=exc.status_code, content={'detail': str(exc)})

    @app.get('/health', tags=['status'])
    def health(request: Request):
        return {'status': 'ok', 'service': 'ai-activity-drilling', 'version': '3.0.0',
                'models_loaded': sorted(request.app.state.predictor.sessions)}

    @app.get('/api/v1/models', tags=['status'], dependencies=[Depends(require_key)])
    def models(request: Request):
        predictor = request.app.state.predictor
        return {name: {'classes': predictor.labels[name], 'features': predictor.columns[name]}
                for name in predictor.sessions}

    async def do_predict(mode: Mode, records: list[dict[str, Any]], request: Request):
        try:
            # Fast-fail validation ahead of expensive ONNX inference.
            feature_matrix(records, mode, request.app.state.predictor.columns[mode])
            results = await asyncio.to_thread(request.app.state.predictor.predict, mode, records)
        except InvalidSensorRecord as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {'mode': mode, 'total_rows': len(results), 'results': results}

    @app.post('/api/v1/predict/activity', tags=['inference'], dependencies=[Depends(require_key)])
    async def predict_activity(body: PredictionInput, request: Request):
        return await do_predict('drilling', body.records, request)

    @app.post('/api/v1/predict/casing', tags=['inference'], dependencies=[Depends(require_key)])
    async def predict_casing(body: PredictionInput, request: Request):
        return await do_predict('casing_trip', body.records, request)

    # Preserve the old manual batch endpoint shapes for easier frontend migration.
    @app.post('/predict-activity', tags=['legacy'], deprecated=True, dependencies=[Depends(require_key)])
    async def legacy_activity(records: list[dict[str, Any]], request: Request):
        if not 1 <= len(records) <= 500:
            raise HTTPException(422, detail='Send 1–500 records')
        answer = await do_predict('drilling', records, request)
        return {'total_rows': answer['total_rows'], 'results': answer['results']}

    @app.post('/predict-casing', tags=['legacy'], deprecated=True, dependencies=[Depends(require_key)])
    async def legacy_casing(records: list[dict[str, Any]], request: Request):
        if not 1 <= len(records) <= 500:
            raise HTTPException(422, detail='Send 1–500 records')
        answer = await do_predict('casing_trip', records, request)
        return {'total_rows': answer['total_rows'], 'results': answer['results']}

    @app.get('/api/v1/wells', tags=['simulator'], dependencies=[Depends(require_key)])
    async def list_wells(pipeline: SyncPipeline = Depends(service)):
        return {'data': await pipeline.client.wells(settings.selected_wells)}

    @app.get('/api/v1/simulator/sensors/latest', tags=['simulator'], dependencies=[Depends(require_key)])
    async def simulator_latest(pipeline: SyncPipeline = Depends(service)):
        # Every call fetches current raw sensor data from Laravel; NO inference or database writes.
        return await pipeline.latest_sensors()

    @app.get('/api/v1/simulator/sensors/recent', tags=['simulator'], dependencies=[Depends(require_key)])
    async def simulator_recent(per_well: int = Query(default=10, ge=1, le=100),
                               pipeline: SyncPipeline = Depends(service)):
        # Grouped latest N raw readings for every well; does not touch prediction history.
        return await pipeline.recent_sensors(per_well)

    @app.post('/api/v1/wells/{well_id}/sync', tags=['synchronization'], dependencies=[Depends(require_key)])
    async def sync_well(well_id: int, limit: int = Query(default=settings.poll_limit, ge=1, le=500),
                        max_pages: int = Query(default=settings.poll_max_pages, ge=1, le=100),
                        pipeline: SyncPipeline = Depends(service)):
        if well_id <= 0:
            raise HTTPException(status_code=422, detail='well_id must be positive')
        return await pipeline.sync_well(well_id, limit=limit, max_pages=max_pages)

    @app.post('/api/v1/sync-all', tags=['synchronization'], dependencies=[Depends(require_key)])
    async def sync_all(limit: int = Query(default=settings.poll_limit, ge=1, le=500),
                       max_pages: int = Query(default=settings.poll_max_pages, ge=1, le=100),
                       pipeline: SyncPipeline = Depends(service)):
        return await pipeline.sync_all(limit=limit, max_pages=max_pages)

    @app.get('/api/v1/predictions/latest', tags=['predictions'], dependencies=[Depends(require_key)])
    def latest_for_all_wells(mode: Mode | None = None, limit: int = Query(default=100, ge=1, le=500),
                             repository: PredictionStore = Depends(store)):
        rows = repository.latest_all(mode=mode, limit=limit)
        return {'total': len(rows), 'data': rows}

    @app.get('/api/v1/scheduler/status', tags=['synchronization'], dependencies=[Depends(require_key)])
    def scheduler_status(repository: PredictionStore = Depends(store)):
        return repository.scheduler_status(settings.scheduler_interval)

    @app.get('/api/v1/predictions', tags=['predictions'], dependencies=[Depends(require_key)])
    def history(well_id: int | None = Query(default=None, ge=1), mode: Mode | None = None,
                limit: int = Query(default=100, ge=1, le=500), after_id: int = Query(default=0, ge=0),
                before_id: int | None = Query(default=None, ge=1),
                repository: PredictionStore = Depends(store)):
        if before_id is not None and after_id > 0:
            raise HTTPException(422, detail='Use after_id for new results OR before_id for older results, not both')
        rows = repository.history(well_id, mode, limit, after_id, before_id)
        return {'total': len(rows), 'data': rows,
                'next_cursor': max([after_id] + [r['id'] for r in rows]),
                'next_before_id': min([r['id'] for r in rows]) if rows else None}

    @app.get('/api/v1/wells/{well_id}/predictions/latest', tags=['predictions'], dependencies=[Depends(require_key)])
    def latest(well_id: int, mode: Mode | None = None, repository: PredictionStore = Depends(store)):
        row = repository.latest(well_id, mode)
        if row is None:
            raise HTTPException(404, detail='No prediction stored for this well')
        return {'data': row}

    @app.get('/api/v1/stats', tags=['predictions'], dependencies=[Depends(require_key)])
    def stats(repository: PredictionStore = Depends(store)):
        return repository.stats()

    return app
