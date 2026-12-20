FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-docker.txt ./requirements-docker.txt
RUN python -m pip install --no-cache-dir --requirement requirements-docker.txt

COPY config/ ./config/
COPY src/ ./src/

RUN groupadd --system --gid 10001 callsathi \
    && useradd --system --uid 10001 --gid callsathi --home-dir /app --shell /usr/sbin/nologin callsathi \
    && mkdir -p /app/logs /app/data \
    && chown -R callsathi:callsathi /app/logs /app/data

USER 10001:10001

CMD ["python", "-m", "src.main", "start"]
