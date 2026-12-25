#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ -e results ]; then
  echo "Use a fresh working copy without results. See README.md." >&2
  exit 1
fi
export PY=python WORKERS="${WORKERS:-2}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
sh scripts/prepare.sh
mkdir -p results/logs results/summary
python theory/closed_form_grid.py
python theory/e8_beta_monotone.py
python theory/e8_exact_check.py
python synthetic/run_labels.py --workers "$WORKERS"
python synthetic/run_loads.py --reps 24 --workers "$WORKERS"
python evaluation/analyze_synthetic.py
python evaluation/analyze_synthetic.py contrasts
xargs -P "$WORKERS" -L 1 python scripts/run_real.py < scripts/real_queue.txt
python scripts/run_real.py London --set A
python evaluation/analyze_real.py
SAUC_LABELS_OUT=synthetic_labels_v2 python synthetic/run_labels.py --workers "$WORKERS"
SAUC_LOADS_OUT=synthetic_loads_v2 python synthetic/run_loads.py --reps 24 --workers "$WORKERS"
sh scripts/elr_queue.sh
python evaluation/persistence.py
sh scripts/e10_run.sh
python evaluation/analyze_elr.py
sh scripts/e7_run.sh
python evaluation/variants.py
python scripts/run_real.py Ausgrid3 --elr
python scripts/run_real.py London2 --elr
python evaluation/confirm.py
python evaluation/confirm.py --extras
python evaluation/persistence.py Ausgrid_A_gt_null1_p0.7_elr_lite ECL_A_gt_null1_p0.7_elr_lite London_A_gt_null1_p0.7_elr_lite Ausgrid_A_gt_null1_p0_elr_lite Ausgrid3_A_gt_elr London2_A_gt_elr
python evaluation/e9_feedback.py
python ../../publication/paper/sensitivity.py
python ../../publication/paper/london_support.py
python ../../publication/paper/figures.py
