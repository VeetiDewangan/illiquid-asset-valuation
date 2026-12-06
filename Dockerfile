# Lightweight reproducible container for the Credence Flask workbench.
FROM python:3.12.3-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.txt

COPY pyproject.toml run_app.py ./
COPY src/ ./src/

RUN useradd --create-home --shell /bin/bash credence \
    && chown -R credence:credence /app
USER credence

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

CMD ["python", "-m", "flask", "--app", "run_app:app", "run", "--host=0.0.0.0", "--port=5000", "--no-debug", "--no-reload", "--no-debugger"]
