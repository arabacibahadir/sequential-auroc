#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
cd ../calendar_null
shasum -a 256 -c inputs.sha256
python london.py
python prepare.py
cd ../sequential_auc
shasum -a 256 -c configs/data_checksums.sha256
python scripts/prepare_confirm.py
shasum -a 256 -c configs/data_checksums_confirm.sha256
