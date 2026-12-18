# NeuroLens REST API (decision-support software; not for clinical use without validation).
# Build:  docker build -t neurolens .
# Run:    docker run -p 8000:8000 -e NEUROLENS_API_KEYS=key1,key2 -e NEUROLENS_DEID_SALT=<secret> -v neurolens-data:/data neurolens
# The API refuses every request without NEUROLENS_API_KEYS (D86); NEUROLENS_DEID_SALT should be set (otherwise a warning is logged).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
# pinned release dependencies first (layer cache), then the package itself
COPY requirements.lock pyproject.toml README.md ./
RUN pip install -r requirements.lock
COPY src ./src
COPY configs ./configs
COPY schemas ./schemas
RUN pip install --no-deps -e . && useradd --create-home --uid 10001 neurolens && mkdir /data && chown neurolens /data

USER neurolens
WORKDIR /data
ENV NEUROLENS_AUDIT_LOG=/data/audit.jsonl
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["neurolens", "serve", "--host", "0.0.0.0", "--port", "8000"]
