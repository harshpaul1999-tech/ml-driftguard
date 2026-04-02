FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY . .

RUN pip install --upgrade pip \
    && pip install --upgrade setuptools wheel \
    && pip install ".[full]"

EXPOSE 8000

CMD ["python", "-m", "driftguard", "bootstrap-serve", "--host", "0.0.0.0", "--port", "8000"]
