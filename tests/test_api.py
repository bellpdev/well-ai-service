from dataclasses import replace
import numpy as np
from fastapi.testclient import TestClient
import pytest
import ai_service.api as api
from ai_service.config import Settings
from test_inference import DRILLING, CASING


class FakePredictor:
    def __init__(self, threads):
        self.sessions = {'drilling': object(), 'casing_trip': object()}
        self.columns = {
            'drilling': ['mudflowin','rpm','woba','rotary_drilling_signal', 'slide_drilling_signal',
                         'other_activity_signal','Hookload','torqa','blockpos'],
            'casing_trip': ['speeddown','speedup','stppress','mudflowin','hklda','blockpos'],
        }
        self.labels = {'drilling': {0: 'Rotary Drilling'}, 'casing_trip': {0: 'Moving'}}
    def predict(self, mode, records):
        return [{'prediction_code': 0, 'prediction_label': 'Moving' if mode=='casing_trip' else 'Rotary Drilling',
                 'confidence': .9,'confidence_level':'High','probabilities':{'demo': .9}} for _ in records]


class FakeClient:
    def __init__(self,*args,**kwargs):
        pass
    async def close(self):
        pass
    async def stream(self, well_id, after_id, limit):
        if after_id:
            return {'status':'success', 'data':[], 'next_cursor':after_id, 'has_more':False}
        return {'status':'success', 'data':[
            {**DRILLING, 'well_name':'Test Well'},
            {**CASING, 'hookload':110, 'well_name':'Test Well'},
        ], 'next_cursor':2, 'has_more':False}
    async def wells(self,selected_ids=None):
        return [{'id':1,'name':'Test Well'}]


def test_api_auth_predict_sync_and_history(tmp_path, monkeypatch):
    monkeypatch.setattr(api, 'ONNXPredictor', FakePredictor)
    monkeypatch.setattr(api, 'SensorClient', FakeClient)
    app = api.create_app(Settings(ai_api_key='123-secret', database_path=tmp_path/'test.db', max_retries=0))
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        assert client.post('/api/v1/wells/1/sync').status_code == 401
        headers = {'X-API-Key':'123-secret'}
        response = client.post('/api/v1/predict/activity',headers=headers,json={'records':[DRILLING]})
        assert response.status_code == 200, response.text
        assert response.json()['results'][0]['prediction_label'] == 'Rotary Drilling'
        assert client.post('/predict-casing',headers=headers,json=[CASING]).status_code == 200
        assert client.post('/api/v1/predict/activity',headers=headers,json={'records':[{'md':1}]}).status_code == 422
        response = client.post('/api/v1/wells/1/sync',headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()['new_predictions'] == 2
        assert client.post('/api/v1/wells/1/sync',headers=headers).json()['new_predictions'] == 0
        history = client.get('/api/v1/predictions?well_id=1',headers=headers).json()
        assert history['total'] == 2
        assert client.get('/api/v1/wells/1/predictions/latest',headers=headers).status_code == 200
        assert client.get('/api/v1/stats',headers=headers).json()['predictions'] == 2
        assert client.post('/api/v1/sync-all',headers=headers).status_code == 200
        assert client.get('/api/v1/wells',headers=headers).json()['data'][0]['id'] == 1
