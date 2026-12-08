.PHONY: data test run report external60 external60-report clean

PYTHON ?= python

data:
	$(PYTHON) data/download_and_prepare.py

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest tests/ -q

run:
	$(PYTHON) experiments/run_benchmarks.py --config configs/benchmark.yaml
	$(PYTHON) experiments/run_robustness.py --config configs/benchmark.yaml
	$(PYTHON) experiments/run_diagnostics.py
	$(PYTHON) experiments/run_gap_validation.py --config configs/benchmark.yaml

report:
	$(PYTHON) experiments/verify_results_integrity.py
	$(PYTHON) experiments/generate_analysis.py
	$(PYTHON) experiments/export_tables.py

external60:
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 $(PYTHON) -u experiments/run_external_60ds.py

external60-report:
	$(PYTHON) -u experiments/make_external_60ds_report.py
	$(PYTHON) -u experiments/export_external_60ds_pdf.py

clean:
	rm -rf __pycache__ .pytest_cache src/**/__pycache__ tests/__pycache__ experiments/__pycache__ experiments_v2/__pycache__ experiments_v3/__pycache__ data/__pycache__ data_v2/__pycache__ data_v3/__pycache__
