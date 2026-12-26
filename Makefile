.PHONY: setup train serve test lint format typecheck docker-up docker-down helm-lint tf-validate pipeline drift clean

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy

setup:
	python3 -m venv .venv
	$(PIP) install -U pip setuptools wheel
	$(PIP) install -e ".[dev]"

train:
	$(PYTHON) -m mlops_platform.pipelines.run --config params.yaml

serve:
	$(PYTHON) -m uvicorn mlops_platform.api.app:app --host 0.0.0.0 --port 8000 --reload

test:
	$(PYTEST)

lint:
	$(RUFF) check src tests
	$(RUFF) format --check src tests

format:
	$(RUFF) check --fix src tests
	$(RUFF) format src tests

typecheck:
	$(MYPY) src/mlops_platform

pipeline: train

drift:
	$(PYTHON) -m mlops_platform.monitoring.drift --config params.yaml

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down -v

helm-lint:
	helm lint deploy/helm/mlops-platform
	helm template mlops-platform deploy/helm/mlops-platform -f deploy/helm/mlops-platform/values-staging.yaml >/dev/null
	helm template mlops-platform deploy/helm/mlops-platform -f deploy/helm/mlops-platform/values-prod.yaml >/dev/null

tf-validate:
	terraform -chdir=infra/terraform/environments/staging init -backend=false
	terraform -chdir=infra/terraform/environments/staging validate
	terraform -chdir=infra/terraform/environments/prod init -backend=false
	terraform -chdir=infra/terraform/environments/prod validate
	terraform fmt -check -recursive infra/terraform

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage artifacts data/raw data/processed mlruns
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
