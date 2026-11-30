FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirement.txt ./requirement.txt

# Upgrade pip
RUN pip install --upgrade pip

# Install CPU-only PyTorch
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
RUN pip install -r requirement.txt

# Copy application files
COPY . .

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]