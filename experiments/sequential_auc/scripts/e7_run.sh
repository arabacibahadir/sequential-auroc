#!/bin/sh
set -e
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv/bin/python}
xargs -P ${WORKERS:-3} -L 1 sh -c "$PY scripts/run_real.py \$0 \"\$@\"" < scripts/e7_queue.txt
