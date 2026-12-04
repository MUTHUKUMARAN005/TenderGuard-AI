# TenderGuard AI — container image
# Software-only; no paid AI APIs. All ML runs locally with scikit-learn.
FROM python:3.12-slim

# Avoid interactive prompts and byte-code cache bloat.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source. The trained model, synthetic dataset and
# demonstration fixtures are committed, so they are included here and the
# app loads immediately (no network needed at runtime).
COPY . .

# Create an unprivileged user (security best practice).
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

# Ensure a model exists at runtime (trains one if the committed artifact
# is somehow missing or was retrained on a different Python version).
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

EXPOSE 8501

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
