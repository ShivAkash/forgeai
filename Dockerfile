# syntax=docker/dockerfile:1

FROM node:20-slim AS frontend-builder
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface \
    FORGEAI_CACHE_DIR=/app/.cache/forgeai \
    FORGEAI_WEB_STATE_DIR=/app/runs/web

WORKDIR /app

RUN groupadd --gid 1000 forgeai \
    && useradd --uid 1000 --gid forgeai --create-home --shell /bin/bash forgeai

COPY pyproject.toml requirements.txt README.md DESIGN.md ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch \
    && pip install --no-cache-dir -r requirements.txt

COPY config/ ./config/
COPY prompts/ ./prompts/
COPY samples/ ./samples/
COPY runs/hr_policy/ ./runs/hr_policy/
COPY runs/ship_spares/ ./runs/ship_spares/
COPY runs/unseen_test/ ./runs/unseen_test/
COPY src/ ./src/
COPY web/public/ ./web/public/
COPY --from=frontend-builder /app/web/dist ./web/dist

RUN pip install --no-cache-dir --no-deps -e . \
    && mkdir -p /app/.cache/forgeai /app/.cache/huggingface /app/runs/web \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')" \
    && chown -R forgeai:forgeai /app

USER forgeai

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=3)" || exit 1

CMD ["python", "-m", "uvicorn", "forgeai.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
