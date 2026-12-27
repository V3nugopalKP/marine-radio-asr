
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    --timeout 1000 \
    --retries 10 \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .

# Install project dependencies
RUN pip install --no-cache-dir \
    --index-url https://pypi.org/simple \
    --retries 20 \
    --timeout 1000 \
    -r requirements.txt

# Copy application code
COPY api/ ./api/
COPY src/ ./src/
COPY scripts/ ./scripts/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
