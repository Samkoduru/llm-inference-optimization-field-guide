.PHONY: setup data prefetch smoke sweep fetch charts clean

VENV := .venv/bin

setup:
	uv venv --python 3.12 .venv && $(VENV)/uv pip install -r requirements.txt

data:  ## download Spider (databases + dev.json) and push to the Modal volume
	mkdir -p data/raw
	curl -sL -H "Authorization: Bearer $$HF_TOKEN" -o data/raw/spider_data.zip \
	  https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip
	unzip -q -o data/raw/spider_data.zip -d data/raw/
	$(VENV)/modal volume put inference-opt-data data/raw/spider_data /spider_data

prefetch:  ## cache all 5 checkpoints on a CPU container (never burn GPU on downloads)
	$(VENV)/python scripts/run_sweep.py --prefetch

smoke:  ## 3 configs x 4 tasks, ~$1 -- proves the loop before committing to the sweep
	$(VENV)/python scripts/run_sweep.py --smoke --tag smoke

sweep:  ## the full 28-config matrix
	$(VENV)/python scripts/run_sweep.py --all --tag main

fetch:
	$(VENV)/python scripts/run_sweep.py --fetch --tag main

charts:
	$(VENV)/python src/viz/make_charts.py data/results/main

clean:
	rm -rf blog/figures/*.png data/metrics/summary.csv

explain:  ## regenerate the explainer diagrams
	$(PY) src/viz/explain.py data/results/$(TAG)

figures: charts explain  ## regenerate every figure
