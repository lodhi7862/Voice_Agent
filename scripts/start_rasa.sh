#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

rasa train --domain rasa/domain.yml --data rasa/data --config rasa/config.yml --out rasa/models

rasa run --enable-api --cors "*" --port 5005 --model rasa/models
