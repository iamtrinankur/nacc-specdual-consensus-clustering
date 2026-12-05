.PHONY: data test run report clean

PYTHON ?= python

data:
	$(PYTHON) data/download_and_prepare.py

test:
	$(PYTHON) -m pytest tests/ -v

run:
	$(PYTHON) experiments/run_benchmarks.py --config configs/benchmark.yaml
	$(PYTHON) experiments/run_robustness.py --config configs/benchmark.yaml
	$(PYTHON) experiments/run_diagnostics.py
	$(PYTHON) experiments/run_gap_validation.py --config configs/benchmark.yaml

report:
	$(PYTHON) experiments/verify_results_integrity.py
	$(PYTHON) experiments/generate_analysis.py
	$(PYTHON) experiments/export_tables.py

clean:
	rm -rf __pycache__ .pytest_cache src/**/__pycache__ tests/__pycache__
