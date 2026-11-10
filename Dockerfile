# Python 3.10 on bookworm: pinned deps need py<=3.11, and onnxruntime 1.16 needs glibc<2.41 (execstack)
FROM python:3.10-slim-bookworm

WORKDIR /app

# System dependencies for insightface (C++ build) and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    libopenblas-dev \
    liblapack-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code (config.py and utils/ are required for enhanced features)
COPY main_enhanced.py config.py ./
COPY utils/ ./utils/
COPY face_worker/ ./face_worker/

# Runtime data dirs (mounted as volumes so models/uploads/index survive restarts)
RUN mkdir -p uploads models vector_db

EXPOSE 8000

ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    HOST=0.0.0.0

HEALTHCHECK --interval=30s --timeout=30s --start-period=180s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Single worker: models and the in-memory vector index are per-process
CMD ["uvicorn", "main_enhanced:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
