# Electricity inputs

Obtain the data from the providers under their applicable terms. The paths below are relative to the isolated working directory described in the README. The archive does not distribute the underlying series.

| Panel | Source and local filename |
|---|---|
| Ausgrid | [Solar home electricity archive](https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip) saved as `experiments/calendar_null/aus.zip`. Keep the original ZIP containing the three yearly CSVs. |
| London | [London smart meter mirror](https://huggingface.co/datasets/eeJunCao/London_smart_meter/tree/main/data). Save `train-00000-of-00002.parquet` as `experiments/calendar_null/london.parquet` and `train-00001-of-00002.parquet` as `experiments/sequential_auc/data/confirm/london_part2.parquet`. |
| ECL | [ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86), using the [321-client hourly derivative](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/main/electricity). Save the header and first 18,412 data rows of `electricity.csv` as `experiments/budget_validation/Electricity.train.csv`. Preserve the original bytes and line endings. |

To extract the ECL training portion locally, run the following from the working directory with the downloaded electricity.csv present.

```sh
python - <<'PY'
from pathlib import Path
from itertools import islice
with open('electricity.csv', 'rb') as src:
    rows = list(islice(src, 18413))
if len(rows) != 18413:
    raise ValueError('Incomplete electricity input')
Path('experiments/budget_validation/Electricity.train.csv').write_bytes(b''.join(rows))
PY
```

[Preparation](experiments/sequential_auc/scripts/prepare.sh) verifies [exploratory source hashes](experiments/calendar_null/inputs.sha256), [panel hashes](experiments/sequential_auc/configs/data_checksums.sha256) and [held-out hashes](experiments/sequential_auc/configs/data_checksums_confirm.sha256). A mismatch may indicate a different source revision. The original files are required for byte-level agreement.

The ECL conversion skips 22 initial observations and retains complete days. Ausgrid uses general consumption and aggregates adjacent half-hours by summation. London uses 2013 records with 17,520 finite half-hour values and selects the first 300 qualifying numeric meter IDs per shard before hourly aggregation. The forecasting code selects disjoint primary and auxiliary customer sets. The later Ausgrid evaluation uses the original customers. London uses a different set of customers for the same period.
