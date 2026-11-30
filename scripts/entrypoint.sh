#!/usr/bin/env bash
set -euo pipefail

# Prefer the primary vLLM server; fall back to a local OpenAI-compatible runtime.
eval "$(python /app/scripts/resolve_llm.py --export)"

# If primary dies between resolve and ready, wait_for_services may print new exports.
failover_exports="$(python /app/scripts/wait_for_services.py)"
if [[ -n "${failover_exports}" ]]; then
  eval "${failover_exports}"
  echo "---> LLM switched to fallback after confirm"
fi

echo "---> LLM -> ${SMALL_LLM_BASE_URL} (${SMALL_LLM_MODEL_NAME}) source=${LLM_SOURCE:-unknown}"

python /app/scripts/bootstrap_models.py
exec uvicorn main:app --host 0.0.0.0 --port 8003
