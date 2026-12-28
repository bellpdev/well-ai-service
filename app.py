"""Run with: python -m uvicorn app:app --reload --port 8001"""
from ai_service.api import create_app

app = create_app()
