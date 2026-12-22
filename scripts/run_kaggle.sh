#!/usr/bin/env bash
# Kaggle offline session: run one session of experiments/run_plan.json.
#   bash scripts/run_kaggle.sh <N>          BUDGET=9 overrides the hour budget; ONLINE=1 allows downloads (Hugging Face, PhoNER from GitHub)
# Result: results_<round>_s<N>.zip in $CI_OUTPUT_DIR (default: the repo root), re-packed after every finished job.
set -uo pipefail
cd "$(dirname "$0")/.."
N=${1:?"usage: bash scripts/run_kaggle.sh <session number>"}
python -u scripts/run_session.py --session "$N" ${BUDGET:+--budget-hours "$BUDGET"} ${ONLINE:+--online}
