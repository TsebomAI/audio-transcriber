# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    PYANNOTE_METRICS_ENABLED=0

# ffmpeg нужен pyannote/torchcodec для декодирования аудио
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-сборки torch ставим из официального индекса — образ получается
# в разы меньше, чем с CUDA-вариантом (на GPU см. README, раздел «GPU»)
RUN pip install --no-cache-dir \
        torch==2.16.0 \
        torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/

ENV INPUT_DIR=/data/input \
    OUTPUT_DIR=/data/output

RUN mkdir -p /data/input /data/output

ENTRYPOINT ["python", "-m", "app"]