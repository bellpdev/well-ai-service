"""Backwards compatible CLI: old `python -m ai_service.worker` uses APScheduler v3."""
from .scheduler import main

if __name__ == '__main__':
    main()
