# Portable build - runs anywhere (CI, local dev, judges without an AMD
# box). Ollama runs CPU-only here. See Dockerfile.rocm for the AMD GPU
# deployment used for the actual demo.
FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates git perl zstd && \
    curl --http1.1 -fsSL https://ollama.com/install.sh | sh && \
    rm -rf /var/lib/apt/lists/*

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
COPY vendor/ /vendor/
COPY sample_repos/ /sample_repos/
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENV HIPIFY_PERL_PATH=/vendor/hipify/hipify-perl
ENV PORT=8080
EXPOSE 8080

ENTRYPOINT ["/app/entrypoint.sh"]
