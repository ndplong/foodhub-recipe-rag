FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu124
RUN pip install --no-cache-dir torch --index-url ${TORCH_CUDA_INDEX}

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

COPY main.py rag_service.py config.py pipeline.py ./
COPY scripts ./scripts
COPY rag ./rag
COPY data_preprocess ./data_preprocess

RUN chmod +x /app/scripts/entrypoint.sh

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV HF_HOME=/cache/huggingface
ENV TRANSFORMERS_CACHE=/cache/huggingface
ENV QDRANT_URL=http://qdrant:6333
ENV SMALL_LLM_BASE_URL=http://vllm:8000/v1

EXPOSE 8003

HEALTHCHECK --interval=20s --timeout=10s --retries=15 --start-period=300s \
  CMD curl -sf http://127.0.0.1:8003/health || exit 1

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
