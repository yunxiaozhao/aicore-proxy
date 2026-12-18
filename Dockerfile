FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY config.py proxy.py app.py models.py ./
EXPOSE 6655

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:6655/health', timeout=5)" || exit 1

# --keep-alive 75: outlive typical reverse-proxy idle timeouts (cloudflared/nginx)
# --limit-request-line / field sizes: gunicorn defaults, stated explicitly
CMD ["gunicorn", "--bind", "0.0.0.0:6655", "--timeout", "600", "--graceful-timeout", "30", \
     "--keep-alive", "75", "--worker-class", "gevent", "--worker-connections", "1000", \
     "--limit-request-line", "8190", "--limit-request-field_size", "8190", "app:app"]
