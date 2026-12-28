import asyncio
from dataclasses import replace
from pathlib import Path
import pytest

from ai_service.config import Settings
from ai_service.pipeline import SyncPipeline
from ai_service.sensor_client import SensorAPIError
from ai_service.storage import PredictionStore
from test_inference import DRILLING, CASING


class FakePredictor:
    def __init__(self):
        self.calls = []
    def predict(self, mode, rows):
        self.calls.append((mode, len(rows)))
        return [{'prediction_code': 0, 'prediction_label': mode, 'confidence': .9,
                 'confidence_level': 'High', 'probabilities': {mode: .9}} for _ in rows]


class FakeClient:
    def __init__(self):
        self.calls = []
    async def stream(self, well_id, after_id, limit):
        self.calls.append(after_id)
        if after_id == 0:
            return {'status': 'success', 'data': [DRILLING, CASING], 'next_cursor': 2, 'has_more': True}
        if after_id == 2:
            return {'status': 'success', 'data': [{**DRILLING, 'id': 3}], 'next_cursor': 3, 'has_more': False}
        return {'status': 'success', 'data': [], 'next_cursor': after_id, 'has_more': False}


@pytest.mark.asyncio
async def test_cursor_retry_and_mixed_models(tmp_path):
    client, predictor = FakeClient(), FakePredictor()
    store = PredictionStore(tmp_path/'demo.db')
    p = SyncPipeline(client, predictor, store, Settings(database_path=tmp_path/'demo.db'))
    result = await p.sync_well(1, max_pages=5)
    assert result['processed'] == 3
    assert result['new_predictions'] == 3
    assert result['next_cursor'] == 3
    assert store.stats()['predictions'] == 3
    assert predictor.calls == [('drilling', 1), ('casing_trip', 1), ('drilling', 1)]
    again = await p.sync_well(1)
    assert again['processed'] == 0
    assert client.calls == [0, 2, 3]
    assert store.stats()['predictions'] == 3


@pytest.mark.asyncio
async def test_invalid_row_does_not_move_cursor(tmp_path):
    class BadClient(FakeClient):
        async def stream(self, well_id, after_id, limit):
            return {'status': 'success', 'data': [{**DRILLING, 'rpm': 'nan'}], 'next_cursor': 1, 'has_more': False}
    store = PredictionStore(tmp_path/'demo.db')
    pipeline = SyncPipeline(BadClient(), FakePredictor(), store, Settings(database_path=tmp_path/'demo.db'))
    with pytest.raises(SensorAPIError, match='rpm'):
        await pipeline.sync_well(1)
    assert store.cursor(1) == 0
    assert store.stats()['predictions'] == 0
