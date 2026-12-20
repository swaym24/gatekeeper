#!/usr/bin/env bash
# Whole X-ray pipeline in one go. Stops at the first error.
#   bash scripts/run_xray.sh                       (dataset in data/raw/unifesp)
#   bash scripts/run_xray.sh path/to/unifesp       (dataset elsewhere)
set -euo pipefail
RAW="${1:-data/raw/unifesp}"
OUT=data/processed/xray

echo "== 1/9 preprocess";  python -m src.preprocess unifesp --raw "$RAW" --out "$OUT"
echo "== 2/9 split";       python -m src.split --manifest "$OUT/manifest.csv"
echo "== 3/9 tests";       python -m pytest -q
echo "== 4/9 EDA";         python -m src.eda --manifest "$OUT/manifest_split.csv" --name xray
echo "== 5/9 train";       python -m src.train --manifest "$OUT/manifest_split.csv" --name xray_base
                           python -m src.train --manifest "$OUT/manifest_split.csv" --name xray_robust --robust --epochs 25 --patience 5
                           python -m src.ensemble --name xray --members xray_base,xray_robust
echo "== 6/9 evaluate";    python -m src.evaluate --manifest "$OUT/manifest_split.csv" --name xray
echo "== 7/9 metadata";    python -m src.metadata_model --manifest "$OUT/manifest_split.csv" --name xray
echo "== 8/9 explain";     python -m src.explain --manifest "$OUT/manifest_split.csv" --name xray
echo "== 9/9 stress test"; python -m src.stress_test --manifest "$OUT/manifest_split.csv" --name xray
python scripts/make_samples.py
echo "Done. Results: reports/summary_xray.md, metadata_xray.md, overfit_xray.md, stress_xray.md, eda_xray/"
