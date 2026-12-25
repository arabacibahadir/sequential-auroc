# History dependence and within-group AUROC in sequential prediction

This repository contains the code, study protocol, numerical tables and plots for a study of how earlier outcomes can affect the ranking of later forecasts. The electricity experiments compare logistic regression, histogram gradient boosting and a multilayer perceptron.

## Inspect the reported results

Start with the [11 tables](publication/paper/tables.md), [figures](publication/paper/figures), [protocol and dated changes](experiments/sequential_auc/protocol.md) and [aggregate results](experiments/sequential_auc/results/summary). The protocol records the order of decisions. Its early references to unopened samples describe the state at that time. Section 9 covers the later Ausgrid period and second London sample.

Use Python 3.11 from the repository root. Reading and plotting the saved results requires no meter records or model fitting.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy pandas matplotlib==3.10.1
python publication/paper/verify_tables.py
python publication/paper/figures.py
```

The table checker compares 512 numeric entries with archived summaries or closed forms at the displayed precision. It also checks the holdout and signal preservation statements in Sections 5.1 and 6.5. The plotting script rewrites the PNG and PDF plots, previews and two plot audit files. Rendering can vary with fonts and library versions. Figure 1 is a worked example. Figures 2–9 and A1 use archived results. Matplotlib 3.10.1 was used for the publication plots. The training environment is recorded separately in [pip_freeze.txt](experiments/sequential_auc/configs/pip_freeze.txt).

## Results map

Paths in the right column are relative to `experiments/sequential_auc/results/` unless otherwise indicated.

| Material | Files |
|---|---|
| Table 1 | `theory/closed_form.csv`, `theory/brier_vs_auc.csv` |
| Tables 2–3 | `summary/elr_synthetic_labels.csv`, `summary/elr_synthetic_contrasts.csv` |
| Tables 4–6 | `summary/e7_variants.csv`, `summary/real_memory_Q.csv`, `summary/real_persistence.csv` |
| Table 7 | `summary/elr_band_coverage.csv` |
| Table 8 | `summary/confirm_K1.csv`, `summary/confirm_K2.csv` |
| Tables 9–11 | `summary/e9_feedback.csv`, `summary/real_rhr_contrasts.csv`, `summary/confirm_K2.csv`, [audit CSVs](publication/paper/audit) |
| RHR signal preservation (Section 5.1) | `summary/synthetic_labels_estimators.csv` |
| AUROC differences by gap in the holdouts (Section 6.5) | `summary/confirm_profiles.csv` |
| Seed sensitivity | `real/*/summary.csv`, `real/*/brier.csv`, [MLP differences](publication/paper/audit/mlp_seeds.csv) |
| London time-block sensitivity | `summary/confirm_K1_twoway.csv`, [usable draws and intervals](publication/paper/audit/london_support.csv) |
| Synthetic replicates | `synthetic_labels*`, `synthetic_loads*` |

The `v7_` filenames retain the provenance of supplemental analyses carried forward into the final tables. The 100,000-draw London calculation was post hoc. K1 uses customer-cluster intervals. The weekly continuation reference in Table 7 branches at the start of a week, which can differ from branching at the forecast origin.

## Rebuild from source data

The [data guide](DATA.md) gives the four input files, source locations and preprocessing instructions. Household records, row-level predictions, pair tensors and training logs are excluded. Summary CSVs alone cannot recreate the full bootstrap. Regenerating it requires the original inputs and model fits.

The [full pipeline](experiments/sequential_auc/scripts/reproduce.sh) is intended for a POSIX environment with Python 3.11, `shasum` and `xargs`. It requires a fresh working tree without saved results. To keep the archive intact, create a separate workspace from the repository root.

```sh
work=$(mktemp -d)
mkdir -p "$work/experiments/sequential_auc" "$work/experiments/budget_validation" "$work/experiments/sequential_auc/data/confirm"
cp -R experiments/calendar_null "$work/experiments/"
cp -R publication "$work/"
for entry in configs evaluation sauc scripts synthetic tests theory requirements.txt protocol.md
do
  cp -R "experiments/sequential_auc/$entry" "$work/experiments/sequential_auc/"
done
cd "$work"
pwd
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/sequential_auc/requirements.txt
```

Place the files described in DATA.md under the printed working directory before continuing. The pipeline checks hashes, builds the panels, fits models, recomputes summaries and regenerates figures. Repeated fits and resampling may differ across environments. The original synthetic files and their later ELR extensions are archived separately. The current generators include the extensions.

```sh
WORKERS=2 sh experiments/sequential_auc/scripts/reproduce.sh
python publication/paper/verify_tables.py
```

The [theory and input checks](experiments/sequential_auc/tests) can also be run with `python -m pytest -q experiments/sequential_auc/tests`. The publication snapshot and the raw-data pipeline are separate workflows.

## Scope

This repository includes the electricity and simulation analyses used in the article. Data from third-party providers remain subject to their own terms. AI assistance included code development, analysis and figure preparation. The reproducible analyses and plotting code are provided here.
