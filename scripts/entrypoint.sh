#!/usr/bin/env bash
set -euo pipefail

# Prefer desktop Tailscale vLLM; fall back to Mac Docker Model Runner.
eval "$(python /app/scripts/resolve_llm.py --export)"
echo "---> LLM -> ${SMALL_LLM_BASE_URL} (${SMALL_LLM_MODEL_NAME})"

python /app/scripts/wait_for_services.py
python /app/scripts/bootstrap_models.py
exec uvicorn main:app --host 0.0.0.0 --port 8003
