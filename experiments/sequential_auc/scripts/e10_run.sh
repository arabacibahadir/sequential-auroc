#!/bin/sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export OMP_NUM_THREADS=1
cat scripts/e10_queue.txt | xargs -P ${WORKERS:-3} -L 1 sh -c "$PY scripts/run_real.py \$0 \$@"
