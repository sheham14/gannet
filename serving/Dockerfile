# One image for the API and the worker. Build context is the repo root.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY serving/requirements.txt serving/requirements.txt
RUN pip install --no-cache-dir -r serving/requirements.txt
COPY contracts contracts
COPY gannet/__init__.py gannet/classes.py gannet/preprocess.py gannet/inference.py gannet/tiling.py gannet/fog.py gannet/
COPY serving serving
ENV MODEL_DIR=/models/frcnn-r50-cocostock DEMO_DIR=/app/serving/demo CACHE_DIR=/cache GANNET_ORT_THREADS=2
EXPOSE 8000
CMD ["sh", "-c", "alembic -c serving/alembic.ini upgrade head && uvicorn serving.app.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]
