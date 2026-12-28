"""Source polling -> batched inference -> atomic, idempotent persistence."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from filelock import FileLock, Timeout
from typing import Any
from .config import Settings
from .inference import InvalidSensorRecord, validate_sensor
from .sensor_client import SensorAPIError, SensorClient
from .storage import PredictionStore


class SyncPipeline:
    def __init__(self, client: SensorClient, predictor: Any, store: PredictionStore, settings: Settings):
        self.client = client
        self.predictor = predictor
        self.store = store
        self.settings = settings
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def sync_well(self, well_id: int, limit: int | None = None, max_pages: int | None = None) -> dict[str, Any]:
        if well_id <= 0:
            raise ValueError('well_id must be positive')
        page_limit = limit or self.settings.poll_limit
        page_count = max_pages or self.settings.poll_max_pages
        if not 1 <= page_limit <= 500 or not 1 <= page_count <= 100:
            raise ValueError('limit must be 1..500 and max_pages must be 1..100')

        # Protect concurrent manual API sync and APScheduler sync, even across processes.
        # A timed, per-well OS lock also prevents doing expensive inference twice.
        async with self._locks[well_id]:
            lock = FileLock(str(self.settings.database_path) + f'.well-{well_id}.lock', thread_local=False)
            deadline = asyncio.get_running_loop().time() + self.settings.sync_lock_timeout
            while True:
                try:
                    # timeout=0 is non-blocking; async sleep makes wait cancellation-safe.
                    lock_handle = lock.acquire(timeout=0)
                    break
                except Timeout as exc:
                    if asyncio.get_running_loop().time() >= deadline:
                        raise SensorAPIError(
                            f'Well {well_id} is already being synchronized; retry shortly', 409
                        ) from exc
                    await asyncio.sleep(0.1)
            try:
                return await self._sync_well_pages(well_id, page_limit, page_count)
            finally:
                lock.release()
                del lock_handle

    async def _sync_well_pages(self, well_id: int, page_limit: int, page_count: int) -> dict[str, Any]:
        processed = inserted = skipped = 0
        has_more = False
        cursor = await asyncio.to_thread(self.store.cursor, well_id)
        for _ in range(page_count):
            result = await self.client.stream(well_id, cursor, page_limit)
            batch = result['data']
            next_cursor = result['next_cursor']
            has_more = bool(result.get('has_more', False))
            if not batch:
                if has_more or next_cursor != cursor:
                    raise SensorAPIError('Invalid empty stream response: cursor moved or has_more=true')
                break
            if next_cursor <= cursor:
                raise SensorAPIError('Simulator stream cursor did not advance')

            grouped: dict[str, list[tuple[int, dict[str, Any], dict[str, float]]]] = defaultdict(list)
            last_id = cursor
            for item in batch:
                if not isinstance(item, dict) or not isinstance(item.get('id'), int):
                    raise SensorAPIError('Invalid sensor log ID in simulator stream')
                if item['id'] <= last_id or item['id'] > next_cursor:
                    raise SensorAPIError('Simulator stream logs are not ordered by ascending IDs')
                last_id = item['id']
                if item.get('well_id') != well_id:
                    raise SensorAPIError('Sensor log belongs to a different well')
                mode = item.get('activity_type')
                if mode not in ('drilling', 'casing_trip'):
                    skipped += 1
                    continue
                try:
                    clean = validate_sensor(item, mode)
                except InvalidSensorRecord as exc:
                    raise SensorAPIError(f'Invalid {mode} payload for sensor_log_id={item["id"]}: {exc}') from exc
                grouped[mode].append((item['id'], item, clean))
            if last_id != next_cursor:
                raise SensorAPIError('Simulator next_cursor does not match last returned sensor ID')

            to_save = []
            for mode, items in grouped.items():
                # One ONNX inference invocation per activity mode per API page.
                predictions = await asyncio.to_thread(self.predictor.predict, mode, [entry[1] for entry in items])
                if len(predictions) != len(items):
                    raise SensorAPIError('Prediction count mismatches sensor count')
                for (log_id, raw, clean), prediction in zip(items, predictions):
                    to_save.append({
                        'sensor_log_id': log_id,
                        'mode': mode,
                        'well_name': raw.get('well_name'),
                        'source_recorded_at': raw.get('recorded_at') or raw.get('dt'),
                        'input_data': clean,
                        **prediction,
                    })
            inserted += await asyncio.to_thread(self.store.write_page, well_id, next_cursor, to_save)
            processed += len(batch)
            cursor = next_cursor
            if not has_more:
                break
        return {
            'well_id': well_id,
            'processed': processed,
            'new_predictions': inserted,
            'unsupported_mode_skipped': skipped,
            'next_cursor': cursor,
            'has_more': has_more,
        }

    async def latest_sensors(self) -> dict[str, Any]:
        """One fresh raw sensor sample per well, fetched from Laravel on every GET."""
        wells = await self.client.wells(self.settings.selected_wells)
        semaphore = asyncio.Semaphore(self.settings.latest_concurrency)

        async def fetch(well: dict[str, Any]):
            wid = well.get('id')
            if not isinstance(wid, int) or wid < 1:
                return None, {'well_id': wid, 'error': 'Invalid well ID'}
            async with semaphore:
                try:
                    return await self.client.latest(wid), None
                except SensorAPIError as exc:
                    return None, {'well_id': wid, 'error': str(exc)}

        results = await asyncio.gather(*(fetch(well) for well in wells))
        data = [record for record, _ in results if record is not None]
        errors = [err for _, err in results if err is not None]
        return {'total_wells': len(wells), 'total_sensors': len(data), 'data': data, 'errors': errors}

    async def recent_sensors(self, per_well: int = 10) -> dict[str, Any]:
        """Fetch last N raw Laravel logs of each active/configured well, no DB side effects."""
        if not 1 <= per_well <= 100:
            raise ValueError('per_well must be between 1 and 100')
        wells = await self.client.wells(self.settings.selected_wells)
        semaphore = asyncio.Semaphore(self.settings.latest_concurrency)

        async def fetch(well: dict[str, Any]):
            wid = well.get('id')
            if not isinstance(wid, int) or wid < 1:
                return None, {'well_id': wid, 'error': 'Invalid well ID'}
            async with semaphore:
                try:
                    return {'well_id': wid, 'records': await self.client.recent(wid, per_well)}, None
                except SensorAPIError as exc:
                    return None, {'well_id': wid, 'error': str(exc)}

        results = await asyncio.gather(*(fetch(well) for well in wells))
        grouped = [row for row, _ in results if row is not None]
        errors = [err for _, err in results if err is not None]
        return {'total_wells': len(wells),
                'total_sensors': sum(len(row['records']) for row in grouped),
                'data': grouped, 'errors': errors}

    async def sync_all(self, selected_wells: list[int] | None = None, limit: int | None = None,
                       max_pages: int | None = None) -> dict[str, Any]:
        wells = await self.client.wells(selected_wells or self.settings.selected_wells)
        summaries, errors = [], []
        # Bounded, serial processing intentionally avoids SQLite write contention.
        for well in wells:
            well_id = well.get('id')
            if not isinstance(well_id, int) or well_id <= 0:
                errors.append({'well_id': well_id, 'error': 'Invalid well ID'})
                continue
            try:
                summaries.append(await self.sync_well(well_id, limit, max_pages))
            except (SensorAPIError, ValueError) as exc:
                errors.append({'well_id': well_id, 'error': str(exc)})
        return {'total_wells': len(wells), 'results': summaries, 'errors': errors}
