# ---- Stage 1: train the model ----
FROM python:3.11-slim AS train
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# Install deps before copying code, so code edits
# don't force a reinstall (layer caching)
COPY requirements-train.txt .
RUN pip install -r requirements-train.txt

COPY src/model_training.py .
# Fails the build if test accuracy is below the gate
RUN MODEL_DIR=/app/model python model_training.py

# ---- Stage 2: serve predictions ----
FROM python:3.11-slim AS serve
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/model/iris.tflite
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Unprivileged user to run the server
RUN useradd --create-home --uid 1000 app

COPY src/main.py .
COPY src/templates templates
COPY src/statics statics
# Only the trained model crosses over from stage 1
COPY --from=train /app/model/iris.tflite model/iris.tflite

USER app
EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s \
    --start-period=30s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8080/health', timeout=2)"

CMD ["gunicorn", "-b", "0.0.0.0:8080", "-w", "2", "--timeout", "60", "main:app"]
