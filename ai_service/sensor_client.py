"""Typed access to the *enhanced* Laravel simulator API (no company API dependency)."""
from __future__ import annotations

import asyncio
import logging
from typing import Any
import httpx

logger = logging.getLogger(__name__)


class SensorAPIError(Exception):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class SensorClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10, retries: int = 2, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip('/')
        self.retries = retries
        headers = {'Accept': 'application/json'}
        if token:
            headers['Authorization'] = f'Bearer {token}'
        self.http = httpx.AsyncClient(base_url=self.base_url + '/', headers=headers, timeout=timeout,
                                      transport=transport, follow_redirects=False)

    async def close(self) -> None:
        await self.http.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        for attempt in range(self.retries + 1):
            try:
                response = await self.http.get(path.lstrip('/'), params=params)
                if response.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    await asyncio.sleep(min(0.25 * (2 ** attempt), 2))
                    continue
                if response.status_code == 401:
                    raise SensorAPIError('Laravel simulator rejected SENSOR_API_TOKEN (HTTP 401)', 502)
                if response.status_code == 404:
                    raise SensorAPIError('Laravel well or endpoint not found (HTTP 404)', 404)
                if response.is_error:
                    raise SensorAPIError(f'Laravel simulator returned HTTP {response.status_code}', 502)
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise SensorAPIError('Laravel simulator returned invalid JSON') from exc
                if not isinstance(payload, dict) or payload.get('status') != 'success':
                    raise SensorAPIError('Laravel simulator response is not a success envelope')
                return payload
            except httpx.RequestError as exc:
                if attempt < self.retries:
                    await asyncio.sleep(min(0.25 * (2 ** attempt), 2))
                    continue
                logger.warning('Simulator request failed: %s', type(exc).__name__)
                raise SensorAPIError('Cannot connect to Laravel simulator; verify SENSOR_API_URL') from exc
        raise SensorAPIError('Unable to fetch simulator data')

    async def stream(self, well_id: int, after_id: int, limit: int) -> dict[str, Any]:
        response = await self._get(f'wells/{well_id}/sensor/stream', {'after_id': after_id, 'limit': limit})
        if not isinstance(response.get('data'), list) or not isinstance(response.get('next_cursor'), int):
            raise SensorAPIError('Laravel stream response missing data / next_cursor')
        return response

    async def latest(self, well_id: int) -> dict[str, Any]:
        """Fetch the original sensor reading, without prediction or DB writes."""
        response = await self._get(f'wells/{well_id}/sensor/latest')
        if not isinstance(response.get('data'), dict):
            raise SensorAPIError('Laravel latest response missing sensor data')
        return response['data']

    async def recent(self, well_id: int, limit: int = 10) -> list[dict[str, Any]]:
        """Read newest available Laravel sensor logs, independent of the sync cursor."""
        response = await self._get(f'wells/{well_id}/sensor/logs', {'limit': limit})
        if not isinstance(response.get('data'), list):
            raise SensorAPIError('Laravel recent logs response missing sensor data')
        return response['data']

    async def wells(self, selected_ids: list[int] | None = None) -> list[dict[str, Any]]:
        if selected_ids:
            # Filter on the server by well ID when using explicitly selected wells.
            result = []
            for wid in selected_ids:
                response = await self._get(f'wells/{wid}')
                if not isinstance(response.get('data'), dict):
                    raise SensorAPIError('Invalid well detail response')
                result.append(response['data'])
            return result
        result = []
        page = 1
        while True:
            response = await self._get('wells', {'status': 'active', 'per_page': 100, 'page': page})
            data = response.get('data')
            if not isinstance(data, dict) or not isinstance(data.get('data'), list):
                raise SensorAPIError('Invalid wells paginated response')
            result.extend(data['data'])
            if page >= int(data.get('last_page', page)):
                return result
            page += 1
            if page > 100:
                raise SensorAPIError('Too many wells pages; configure AI_WELL_IDS to limit the scan')
