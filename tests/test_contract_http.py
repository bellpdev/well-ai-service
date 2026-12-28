"""Simulates the real Laravel enhanced endpoint envelopes over HTTP transport."""
import httpx
import pytest
from ai_service.config import Settings
from ai_service.pipeline import SyncPipeline
from ai_service.sensor_client import SensorClient
from ai_service.storage import PredictionStore
from test_inference import CASING


class Predictor:
    def predict(self, mode, records):
        assert mode == 'casing_trip'
        assert len(records) == 1
        return [{'prediction_code': 1, 'prediction_label': 'Moving', 'confidence': .88,
                 'confidence_level': 'High', 'probabilities': {'Moving': .88}}]


@pytest.mark.asyncio
async def test_real_simulator_contract_mocked_http(tmp_path):
    paths = []
    def handler(request):
        paths.append(str(request.url))
        assert request.headers['authorization'] == 'Bearer laravel-test-token'
        if request.url.path == '/api/wells':
            assert request.url.params['status'] == 'active'
            return httpx.Response(200, json={'status':'success', 'data':{'data':[{'id':1, 'status':'active'}], 'last_page':1}})
        if request.url.path == '/api/wells/1/sensor/stream':
            cursor = int(request.url.params['after_id'])
            return httpx.Response(200, json={'status':'success', 'total': 0 if cursor else 1,
                'data': [] if cursor else [{**CASING, 'well_name':'Sumur Active Alpha', 'hookload':110}],
                'next_cursor':cursor or 2, 'has_more':False})
        raise AssertionError(request.url)
    client = SensorClient('http://127.0.0.1:8000/api', 'laravel-test-token', 1, 0,
                          transport=httpx.MockTransport(handler))
    store = PredictionStore(tmp_path/'db.sqlite3')
    pipeline = SyncPipeline(client, Predictor(), store, Settings(database_path=tmp_path/'db.sqlite3'))
    try:
        one = await pipeline.sync_all()
        assert one['results'][0]['new_predictions'] == 1
        again = await pipeline.sync_all()
        assert again['results'][0]['new_predictions'] == 0
        assert len(store.history()) == 1
        assert any('/sensor/stream' in p for p in paths)
    finally:
        await client.close()
