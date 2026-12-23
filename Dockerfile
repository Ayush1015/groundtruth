# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    GT_CORPUS=/app/corpus \
    GT_ARTIFACTS=/app/artifacts \
    GT_LLM=auto

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data
COPY scripts ./scripts
COPY eval ./eval

# The index is built from the corpus mounted at /app/corpus. The image runs as a
# non-root user, so the artifacts directory has to be writable by that user.
RUN useradd --create-home --uid 10001 groundtruth \
    && mkdir -p /app/artifacts /app/corpus \
    && chown -R groundtruth:groundtruth /app/artifacts /app/corpus
USER groundtruth

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "groundtruth.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
