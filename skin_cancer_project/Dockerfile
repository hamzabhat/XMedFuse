# --- Stage 1: Builder ---
FROM python:3.10-slim AS builder
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip

# Install torch and torchvision (CPU versions)
RUN pip install --no-cache-dir \
    torch==2.1.0 \
    torchvision==0.16.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Copy the service-specific requirements
COPY requirements.txt .

# Install the rest of the requirements
RUN pip install --no-cache-dir -r requirements.txt

# --- Stage 2: Final Image ---
FROM python:3.10-slim
WORKDIR /app

RUN useradd -m -s /bin/bash appuser

# Copy the Python environment from the builder stage
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy your application code and model artifacts
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser outputs/ ./outputs/

# --- FIX: Create temp_uploads as root, THEN give appuser ownership ---
RUN mkdir temp_uploads && chown appuser:appuser temp_uploads

# --- NOW we switch to the non-privileged user ---
USER appuser

# This service runs on port 5001
EXPOSE 5001
ENV PYTHONUNBUFFERED=1

# --- FIX: Add /app/src to the PYTHONPATH ---
ENV PYTHONPATH="${PYTHONPATH}:/app/src"

# Run gunicorn on port 5001
CMD ["gunicorn", "--bind", "0.0.0.0:5001", "src.inference:app"]

