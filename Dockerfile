FROM python:3.12-slim

WORKDIR /app

# Install dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and data
COPY *.py ./
COPY data/ ./data/

# Default command: train → evaluate → predict → monitor
CMD ["bash", "-c", \
     "python train.py && python evaluate.py && python predict.py && python monitor.py"]
