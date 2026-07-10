FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates zstd && \
    curl -fsSL https://ollama.com/install.sh | sh && \
    rm -rf /var/lib/apt/lists/*

# Bake the model weights into the image so no download is needed at grading
# time (2B-3B 4-bit model, fits the 4GB RAM grading budget).
ENV LOCAL_MODEL_NAME=qwen2.5-coder:3b
RUN (ollama serve > /tmp/ollama-build.log 2>&1 &) && \
    sleep 5 && \
    ollama pull ${LOCAL_MODEL_NAME} && \
    (pkill ollama || true) && \
    sleep 1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
