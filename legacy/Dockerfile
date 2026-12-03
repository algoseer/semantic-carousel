FROM python:3.10-slim

WORKDIR /client

# Install system dependencies for opencv and PIL
RUN apt-get update && \
    apt-get install -y libsm6 libxext6 libgl1-mesa-glx libglib2.0-0 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY build_faiss_db.py .
COPY get_faiss_stats.py .
COPY app.py .

# ENTRYPOINT ["python", "build_faiss_db.py"]