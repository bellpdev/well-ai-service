"""Additional contract checks for automatic all-well sync and APScheduler v3."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

import ai_service.api as api
import ai_service.scheduler as scheduler
from ai_service.config import Settings
from ai_service.pipeline import SyncPipeline
from ai_service.sensor_client import SensorClient
from ai_service.storage import PredictionStore
from test_api import FakePredictor
from test_inference import DRILLING, CASING


@pytest.mark.asyncio
async def test_latest_sensors_reads_all_active_wells_without_predictions(tmp_path):
    seen = []

    def responder(request: httpx.Request):
        seen.append(str(request.url))
        if request.url.path == '/api/wells':
            return httpx.Response(200, json={'status': 'success', 'data': {
                'data': [{'id': 1, 'name': 'Well 1'}, {'id': 2, 'name': 'Well 2'}], 'last_page': 1}})
        if request.url.path == '/api/wells/1/sensor/latest':
            return httpx.Response(200, json={'status': 'success', 'data': {'id': 8, 'well_id': 1, **DRILLING}})
        if request.url.path == '/api/wells/2/sensor/latest':
            return httpx.Response(404, json={'status': 'error', 'message': 'No logs'})
        raise AssertionError(request.url)

    client = SensorClient('http://127.0.0.1:8000/api', '', 1, 0, httpx.MockTransport(responder))
    settings = Settings(database_path=tmp_path/'predictions.db')
    store = PredictionStore(settings.database_path)
    try:
        response = await SyncPipeline(client, FakePredictor(2), store, settings).latest_sensors()
        assert response['total_wells'] == 2
        assert response['total_sensors'] == 1
        assert response['data'][0]['well_id'] == 1
        assert len(response['errors']) == 1
        assert '/api/wells/1/sensor/latest' in '\n'.join(seen)
        assert store.stats()['predictions'] == 0
    finally:
        await client.close()


def test_api_scheduler_status_and_all_latest(tmp_path, monkeypatch):
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def close(self):
            pass

        async def wells(self, ids=None):
            return [{'id': 1, 'status': 'active'}, {'id': 2, 'status': 'active'}]

        async def latest(self, well_id):
            return {'well_id': well_id, 'id': well_id * 5, 'activity_type': 'casing_trip'}

        async def recent(self, well_id, limit):
            return [{'well_id': well_id, 'id': well_id * 10 + n} for n in range(limit)]

        async def stream(self, well_id, after_id, limit):
            if after_id > 0:
                return {'data': [], 'next_cursor': after_id, 'has_more': False}
            item = {**(CASING if well_id == 1 else DRILLING), 'well_id': well_id,
                    'id': well_id * 10, 'well_name': f'Well {well_id}'}
            return {'data': [item], 'next_cursor': well_id * 10, 'has_more': False}

    monkeypatch.setattr(api, 'ONNXPredictor', FakePredictor)
    monkeypatch.setattr(api, 'SensorClient', FakeClient)
    settings = Settings(database_path=tmp_path/'api.db', ai_api_key='password', scheduler_interval=60)
    app = api.create_app(settings)
    headers = {'X-API-Key': 'password'}
    with TestClient(app) as client:
        assert client.get('/api/v1/scheduler/status').status_code == 401
        before = client.get('/api/v1/scheduler/status', headers=headers).json()
        assert before['active_recently'] is False
        assert before['interval_seconds'] == 60

        fresh = client.get('/api/v1/simulator/sensors/latest', headers=headers)
        assert fresh.status_code == 200, fresh.text
        assert fresh.json()['total_sensors'] == 2
        recent = client.get('/api/v1/simulator/sensors/recent?per_well=3', headers=headers)
        assert recent.status_code == 200
        assert recent.json()['total_sensors'] == 6
        assert len(recent.json()['data'][0]['records']) == 3
        assert client.get('/api/v1/simulator/sensors/recent?per_well=101', headers=headers).status_code == 422
        assert client.get('/api/v1/stats', headers=headers).json()['predictions'] == 0

        first = client.post('/api/v1/sync-all', headers=headers).json()
        assert first['total_wells'] == 2
        assert sum(x['new_predictions'] for x in first['results']) == 2
        second = client.post('/api/v1/sync-all', headers=headers).json()
        assert sum(x['new_predictions'] for x in second['results']) == 0

        latest = client.get('/api/v1/predictions/latest', headers=headers).json()
        assert latest['total'] == 2
        assert {row['well_id'] for row in latest['data']} == {1, 2}
        assert client.get('/api/v1/predictions/latest?mode=casing_trip', headers=headers).json()['total'] == 1
        assert client.get('/api/v1/predictions', headers=headers).json()['total'] == 2


def test_scheduler_state_updates(tmp_path):
    store = PredictionStore(tmp_path/'db.sqlite3')
    initial = store.scheduler_status()
    assert initial['active_recently'] is False
    store.scheduler_heartbeat(60, '2026-10-14T12:00:00+00:00')
    store.scheduler_started()
    store.scheduler_finished({'total_wells': 1, 'results': [], 'errors': []})
    result = store.scheduler_status()
    assert result['active_recently'] is True
    assert result['last_status'] == 'success'
    assert result['last_summary']['total_wells'] == 1
    store.scheduler_started()
    store.scheduler_finished({'total_wells': 1, 'results': [], 'errors': [{'well_id': 1, 'error': 'offline'}]})
    assert store.scheduler_status()['last_status'] == 'partial_failure'


@pytest.mark.asyncio
async def test_run_cycle_records_history(tmp_path):
    store = PredictionStore(tmp_path/'db.sqlite3')

    class FakePipeline:
        async def sync_all(self):
            return {'total_wells': 2, 'results': [{'new_predictions': 2}], 'errors': []}

    summary = await scheduler.run_cycle(FakePipeline(), store)
    assert summary['total_wells'] == 2
    assert store.scheduler_status()['last_status'] == 'success'


@pytest.mark.asyncio
async def test_real_apscheduler_runs_automatically_and_stops(tmp_path, monkeypatch):
    """Uses original APScheduler package when test dependencies are available."""
    from apscheduler.schedulers.asyncio import AsyncIOScheduler  # ensure real 3.x package is importable
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass
        async def wells(self, ids=None):
            return [{'id': 1}]
        async def stream(self, well_id, after_id, limit):
            if after_id:
                return {'data': [], 'next_cursor': after_id, 'has_more': False}
            return {'data': [{**DRILLING, 'well_id': 1, 'id': 1}], 'next_cursor': 1, 'has_more': False}
        async def close(self):
            pass

    monkeypatch.setattr(scheduler, 'ONNXPredictor', FakePredictor)
    monkeypatch.setattr(scheduler, 'SensorClient', FakeClient)
    settings = Settings(database_path=tmp_path/'schedule.db', scheduler_interval=1,
                        scheduler_run_on_startup=True)
    task = asyncio.create_task(scheduler.run(settings))
    try:
        await asyncio.sleep(1.25)
        assert PredictionStore(settings.database_path).stats()['predictions'] == 1
        status = PredictionStore(settings.database_path).scheduler_status()
        assert status['active_recently'] is True
        assert status['last_status'] == 'success'
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
