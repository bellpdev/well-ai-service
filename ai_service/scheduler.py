"""Dedicated APScheduler process. Never start one in every FastAPI/uvicorn worker.

Start: python -m ai_service.scheduler
One-off: python -m ai_service.scheduler --once
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timezone

from filelock import FileLock, Timeout

from .config import Settings
from .inference import ONNXPredictor
from .pipeline import SyncPipeline
from .sensor_client import SensorClient
from .storage import PredictionStore

logger = logging.getLogger('ai_service.scheduler')


async def run_cycle(pipeline: SyncPipeline, store: PredictionStore) -> dict | None:
    """A single scheduled sync: all active Laravel wells -> batch ONNX -> SQLite."""
    await asyncio.to_thread(store.scheduler_started)
    try:
        summary = await pipeline.sync_all()
    except Exception as exc:
        logger.exception('Automatic simulator prediction failed')
        await asyncio.to_thread(store.scheduler_finished, None, f'{type(exc).__name__}: {exc}')
        return None
    await asyncio.to_thread(store.scheduler_finished, summary)
    logger.info('Automatic prediction: wells=%s, new=%s, errors=%s',
                summary['total_wells'],
                sum(r['new_predictions'] for r in summary['results']),
                len(summary['errors']))
    return summary


async def run(settings: Settings, once: bool = False, interval: int | None = None,
              run_on_startup: bool | None = None) -> None:
    settings.validate()
    seconds = interval if interval is not None else settings.scheduler_interval
    if seconds < 1:
        raise ValueError('Scheduler interval must be at least 1 second')
    predictor = ONNXPredictor(settings.model_threads)
    store = PredictionStore(settings.database_path)
    client = SensorClient(settings.sensor_api_url, settings.sensor_api_token,
                          settings.request_timeout, settings.max_retries)
    pipeline = SyncPipeline(client, predictor, store, settings)

    try:
        if once:
            await run_cycle(pipeline, store)
            return

        # Prevent two independent schedulers writing to the same database.
        # This does not prevent manual API sync; per-well locks do that.
        lock = FileLock(str(settings.database_path) + '.scheduler.lock', thread_local=False)
        try:
            lock_handle = lock.acquire(timeout=0)
        except Timeout as exc:
            raise RuntimeError('A scheduler is already running for this AI_DATABASE_PATH') from exc
        try:
            # Lazy import allows API and manual sync to run even before optional worker startup.
            from apscheduler.schedulers.asyncio import AsyncIOScheduler
            from apscheduler.triggers.interval import IntervalTrigger

            scheduler = AsyncIOScheduler(timezone=timezone.utc)
            first_run = settings.scheduler_run_on_startup if run_on_startup is None else run_on_startup
            sync_job = scheduler.add_job(
                run_cycle, IntervalTrigger(seconds=seconds, timezone=timezone.utc), args=[pipeline, store],
                id='all-wells-prediction', max_instances=1, coalesce=True,
                misfire_grace_time=max(30, seconds),
                next_run_time=datetime.now(timezone.utc) if first_run else None,
            )

            async def heartbeat() -> None:
                next_at = sync_job.next_run_time.isoformat() if sync_job.next_run_time else None
                await asyncio.to_thread(store.scheduler_heartbeat, seconds, next_at)

            scheduler.add_job(heartbeat, IntervalTrigger(seconds=15, timezone=timezone.utc), id='heartbeat',
                              max_instances=1, coalesce=True,
                              next_run_time=datetime.now(timezone.utc))
            scheduler.start()
            logger.info('APScheduler started; every %s seconds, startup_sync=%s', seconds, first_run)
            try:
                await asyncio.Event().wait()  # run until Ctrl+C / process termination
            finally:
                scheduler.shutdown(wait=False)
        finally:
            lock.release()
            del lock_handle
    finally:
        await client.close()


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description='APScheduler: pull all active wells and predict once per minute')
    parser.add_argument('--interval', type=int, default=settings.scheduler_interval,
                        help='Seconds between scheduled runs (default: 60)')
    parser.add_argument('--once', action='store_true', help='Run one sync now and exit, no APScheduler loop')
    parser.add_argument('--no-run-on-startup', action='store_true',
                        help='Do not sync immediately; first run after one interval')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be at least 1 second')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
    try:
        asyncio.run(run(settings, once=args.once, interval=args.interval,
                        run_on_startup=False if args.no_run_on_startup else None))
    except KeyboardInterrupt:
        logger.info('APScheduler stopped')
    except (RuntimeError, ValueError) as exc:
        parser.exit(status=1, message=f'Scheduler error: {exc}\n')


if __name__ == '__main__':
    main()
