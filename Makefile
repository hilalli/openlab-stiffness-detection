DATA ?= data/raw/20250506_openLAB_tests/Data
data:
	python scripts/download_data.py
test:
	OPENLAB_DATA=$(DATA) python -m pytest -q tests
all: test
	python scripts/run_all.py --data $(DATA) --out results

extensions:
	python scripts/run_extensions.py --data data/raw/20250506_openLAB_tests/Data --out results
