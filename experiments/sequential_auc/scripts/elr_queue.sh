#!/bin/sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
for args in "Ausgrid --elr" "ECL --elr" "London --elr" "London --elr --null 1" "Ausgrid --elr --null 1" "ECL --elr --null 1"; do
  $PY scripts/run_real.py $args
done
