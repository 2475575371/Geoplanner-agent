FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY configs ./configs
COPY inputs ./inputs
COPY prompts ./prompts
COPY src ./src
COPY web ./web
COPY README.md ./

# Hugging Face Spaces runs containers as UID 1000; ensure runtime dirs are writable.
RUN mkdir -p /app/working_maps /app/output \
    && chmod -R 777 /app/working_maps /app/output

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/healthz', timeout=3)" || exit 1

CMD ["python", "web/server.py"]
