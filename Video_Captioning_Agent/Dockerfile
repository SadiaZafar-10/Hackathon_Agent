FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates ffmpeg zstd && \
    curl -fsSL https://ollama.com/install.sh | sh && \
    rm -rf /var/lib/apt/lists/*

# Bake the styling model into the image so no download is needed at
# grading time.
ENV LOCAL_MODEL_NAME=qwen2.5:3b-instruct
RUN (ollama serve > /tmp/ollama-build.log 2>&1 &) && \
    sleep 5 && \
    ollama pull ${LOCAL_MODEL_NAME} && \
    (pkill ollama || true) && \
    sleep 1

WORKDIR /app

# CPU-only torch build - far smaller than the default CUDA-enabled wheel,
# and this pipeline never needs a GPU.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the vision model weights into the image too, same reasoning as Ollama.
ENV VISION_MODEL=Salesforce/blip-image-captioning-base
RUN python3 -c "from transformers import BlipProcessor, BlipForConditionalGeneration; \
    BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base'); \
    BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-base')"

COPY app/ ./
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
