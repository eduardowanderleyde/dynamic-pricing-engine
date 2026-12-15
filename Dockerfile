FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY tests ./tests

RUN python -m src.data.generate_pricing_data --output-dir data --n-days 365 --seed 42 && \
    python -m src.models.train_and_optimize --history-path data/processed/pricing_history.csv --models-dir models

EXPOSE 8000 8501
