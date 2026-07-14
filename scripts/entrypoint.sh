#!/usr/bin/env bash
set -euo pipefail

python /app/scripts/wait_for_services.py
python /app/scripts/bootstrap_models.py
exec uvicorn main:app --host 0.0.0.0 --port 8003
