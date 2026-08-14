.PHONY: help setup data features train thresholds demo demo-stream backtest loadtest drift \
        test lint typecheck report ui api clean up down logs all

PY      ?= .venv/Scripts/python.exe          # Windows; on Linux/macOS: .venv/bin/python
UV      ?= uv
POLICY  ?= configs/policy_v2.yaml
TPS     ?= 500
DURATION?= 30
DAYS    ?= 90
export PYTHONPATH := src

help:
	@echo "make setup       install dependencies (uv sync)"
	@echo "make all         data -> features -> train -> thresholds -> drift baseline"
	@echo "make demo        end-to-end: stream, score, report (needs 'make all' once)"
	@echo "make test        pytest, including the feature-parity gate"
	@echo "make backtest    counterfactual report for POLICY=$(POLICY)"
	@echo "make loadtest    latency histogram at TPS=$(TPS)"
	@echo "make drift       inject a fraud-mix shift and time the detection"
	@echo "make ui          streamlit analyst queue"
	@echo "make up/down     docker compose stack"

setup:
	$(UV) sync --extra dev

# ---------------------------------------------------------------- pipeline
data:
	$(PY) -m data.generate_history --days $(DAYS)

features:
	$(PY) -m training.build_features

train:
	$(PY) -m training.pipeline

thresholds:
	$(PY) -m policy.fit
	$(PY) -m policy.fit --costs configs/costs_v2.yaml --output artifacts/thresholds_v2.json

drift-baseline:
	$(PY) -m monitoring.drift --fit

all: data features train thresholds drift-baseline
	@echo "pipeline complete - artifacts/ and reports/ are populated"

# ------------------------------------------------------------------- demo
demo:
	$(PY) scripts/run_demo.py --tps 200 --duration 20 --fraud-rate 0.05

demo-stream:
	$(PY) -m simulator.producer --tps $(TPS) --duration 60 --drift-after 30

api:
	$(PY) -m serving.app

ui:
	.venv/Scripts/streamlit.exe run dashboards/streamlit_app.py

# ------------------------------------------------------------- evaluation
backtest:
	$(PY) -m backtest.harness --policy $(POLICY) --days 30

loadtest:
	$(PY) -m serving.loadtest --tps $(TPS) --duration $(DURATION)

loadtest-http:
	$(PY) -m serving.loadtest --tps $(TPS) --duration $(DURATION) --url http://localhost:8080/decide

drift:
	$(PY) -m monitoring.drift --simulate --days 20 --drift-after-day 10

report:
	$(PY) -m monitoring.exporter
	$(PY) -m training.report

# ------------------------------------------------------------------ checks
test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow"

lint:
	.venv/Scripts/ruff.exe check src tests
	.venv/Scripts/ruff.exe format --check src tests

typecheck:
	.venv/Scripts/mypy.exe

# ------------------------------------------------------------------ docker
up:
	docker compose up -d --build
	@echo "api      -> http://localhost:8080/docs"
	@echo "queue    -> http://localhost:8501"
	@echo "grafana  -> http://localhost:3000"
	@echo "mlflow   -> http://localhost:5000"

down:
	docker compose down -v

logs:
	docker compose logs -f api scorer

clean:
	rm -rf data/features data/decisions data/bus reports/*.csv reports/*.json reports/*.md

