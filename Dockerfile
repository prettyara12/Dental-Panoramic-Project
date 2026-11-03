FROM python:3.12-slim

# Install system dependencies required by OpenCV and PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install CPU-optimized PyTorch
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy all project code and checkpoints
COPY . .

# Hugging Face Spaces uses 7860, Railway/Render use dynamic $PORT
ENV PORT=7860
EXPOSE 7860

# Run with Gunicorn factory pattern (1 worker with multiple threads to handle PyTorch inference safely)
CMD ["sh", "-c", "gunicorn \"app:create_app()\" --bind 0.0.0.0:${PORT:-7860} --timeout 180 --workers 1 --threads 4"]
