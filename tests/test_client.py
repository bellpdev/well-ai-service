import json
import httpx
import pytest
from ai_service.sensor_client import SensorClient, SensorAPIError


@pytest.mark.asyncio
async def test_stream_contract_and_bearer_token():
    def handler(request):
        assert request.url.path == '/api/wells/1/sensor/stream'
        assert request.url.params['after_id'] == '12'
        assert request.headers['authorization'] == 'Bearer demo-token'
        return httpx.Response(200, json={'status':'success','data':[], 'next_cursor':12,'has_more':False})
    client = SensorClient('http://127.0.0.1:8000/api', 'demo-token', 1, 0, transport=httpx.MockTransport(handler))
    try:
        result = await client.stream(1, 12, 50)
        assert result['next_cursor'] == 12
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_invalid_auth_clean_error():
    client = SensorClient('http://127.0.0.1:8000/api','bad', 1, 0,
                          transport=httpx.MockTransport(lambda req: httpx.Response(401)))
    try:
        with pytest.raises(SensorAPIError, match='SENSOR_API_TOKEN'):
            await client.stream(1, 0, 10)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_wells_paginated():
    def handler(request):
        if request.url.path == '/api/wells':
            page = int(request.url.params['page'])
            return httpx.Response(200,json={'status':'success','data':{'data':[{'id':page}], 'last_page':2}})
        raise AssertionError(str(request.url))
    client=SensorClient('http://127.0.0.1:8000/api','',1,0,transport=httpx.MockTransport(handler))
    try:
        assert [w['id'] for w in await client.wells()] == [1,2]
    finally:
        await client.close()
