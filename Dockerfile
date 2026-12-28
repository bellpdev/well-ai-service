FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .env.example ./
COPY ai_service ./ai_service
COPY artifacts ./artifacts
COPY artifacts-ct ./artifacts-ct
RUN mkdir -p /app/data && useradd -u 10001 -m appuser && chown -R appuser:appuser /app/data
USER appuser
ENV AI_DATABASE_PATH=/app/data/predictions.sqlite3
EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
