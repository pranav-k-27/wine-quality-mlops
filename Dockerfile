# Wine Quality Model - Production Dockerfile
FROM python:3.9-slim

# Labels
LABEL maintainer="mlops@example.com"
LABEL version="1.0.0"
LABEL description="Wine Quality Prediction API"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH="/app/models/model.pkl" \
    SCALER_PATH="/app/models/scaler.pkl" \
    PORT=8000

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY src/models/ ./models/

# Create models directory if not exists
RUN mkdir -p /app/models

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["python", "-m", "uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]