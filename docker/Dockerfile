# Multi-stage Dockerfile for Documentation Assistant
# Optimized for size and build time

# ============================================
# Stage 1: Builder
# ============================================
FROM python:3.11-slim as builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --user -r requirements.txt

# ============================================
# Stage 2: Model Downloader
# ============================================
FROM python:3.11-slim as model-downloader

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

WORKDIR /app

# Copy source code
COPY src/ src/
COPY config.py .
COPY requirements.txt .

# Create model cache directory
RUN mkdir -p /models_cache

# Download models during build (optional - can be done at runtime)
# This increases image size but reduces startup time
# Uncomment the following to pre-download models:
# RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small', cache_dir='/models_cache')"

# ============================================
# Stage 3: Runtime
# ============================================
FROM python:3.11-slim as runtime

# Install runtime dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN useradd -m -u 1000 appuser

# Set working directory
WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH

# Copy application code
COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser config.py .
COPY --chown=appuser:appuser main.py .
COPY --chown=appuser:appuser requirements.txt .

# Copy models if they were downloaded
COPY --from=model-downloader --chown=appuser:appuser /models_cache /app/models_cache

# Create necessary directories
RUN mkdir -p /app/data/raw /app/data/processed /app/data/index /app/logs /app/mlruns \
    && chown -R appuser:appuser /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    MODEL_CACHE_DIR=/app/models_cache \
    DATA_DIR=/app/data \
    LOG_FILE=/app/logs/app.log

# Switch to non-root user
USER appuser

# Expose ports
EXPOSE 8000 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Default command (can be overridden)
CMD ["python", "main.py", "api"]
