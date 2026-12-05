# One-command full NACC reproduction script for Windows PowerShell
$ErrorActionPreference = "Stop"

Write-Host "[1/5] Preparing datasets..."
python data/download_and_prepare.py

Write-Host "[2/5] Running test suite..."
python -m pytest tests/ -v

Write-Host "[3/5] Running main benchmark..."
python experiments/run_benchmarks.py --config configs/benchmark.yaml

Write-Host "[4/5] Running robustness curves & cluster fingerprints..."
python experiments/run_robustness.py --config configs/benchmark.yaml

Write-Host "[5/5] Running diagnostics, statistical analysis, tables, and gap validation..."
python experiments/run_diagnostics.py
python experiments/verify_results_integrity.py
python experiments/generate_analysis.py
python experiments/export_tables.py
python experiments/run_gap_validation.py
