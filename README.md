# MLOps Platform

End-to-end production MLOps platform for real-time transaction fraud and risk scoring. The repository covers the full lifecycle: deterministic data generation, schema validation, feature engineering, model training, evaluation, promotion gates, MLflow tracking, DVC orchestration, FastAPI inference with canary/shadow routing, Prometheus/Grafana observability, Docker, Helm, Kubernetes traffic splitting, Terraform, and GitHub Actions CI/CD.

[![CI](https://github.com/andrepaulodantas/mlops-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/andrepaulodantas/mlops-platform/actions/workflows/ci.yml)
[![CD](https://github.com/andrepaulodantas/mlops-platform/actions/workflows/cd.yml/badge.svg)](https://github.com/andrepaulodantas/mlops-platform/actions/workflows/cd.yml)
[![Retrain](https://github.com/andrepaulodantas/mlops-platform/actions/workflows/ml-retrain.yml/badge.svg)](https://github.com/andrepaulodantas/mlops-platform/actions/workflows/ml-retrain.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Architecture

```mermaid
flowchart LR
    subgraph Data["Data and Features"]
        GEN[Deterministic generator]
        VAL[Schema validation]
        FE[Feature engineering]
    end

    subgraph Train["Training and Registry"]
        TR[HistGradientBoosting]
        EV[Evaluation ROC-AUC / F1]
        GATE[Promotion gate]
        MLF[MLflow tracking and registry]
        ART[Local artifact export]
    end

    subgraph Serve["Serving"]
        API[FastAPI /v1/predict]
        CAN[Canary and shadow routing]
        REG[Registry loader with local fallback]
    end

    subgraph Observe["Observability"]
        PROM[Prometheus]
        GRAF[Grafana]
        DRIFT[PSI and KS drift]
    end

    subgraph Deliver["Delivery"]
        DVC[DVC pipeline]
        DOCKER[Docker Compose]
        HELM[Helm / Kubernetes]
        TF[Terraform EKS]
        CI[GitHub Actions]
    end

    GEN --> VAL --> FE --> TR --> EV --> GATE
    GATE --> MLF
    GATE --> ART
    ART --> REG --> API
    CAN --> API
    API --> PROM --> GRAF
    API --> DRIFT
    DVC --> GEN
    CI --> TR
    CI --> DOCKER
    CI --> HELM
    TF --> HELM
```

The serving path loads a model from an MLflow Model Registry URI when the tracking server is reachable. If credentials, network, or the registry are unavailable, the loader falls back to `artifacts/models/production` so the API still starts locally.

## Repository structure

```text
.
├── src/mlops_platform/
│   ├── api/                 # FastAPI app, schemas, Prometheus metrics
│   ├── data/                # Generation, schema checks, feature engineering
│   ├── models/              # Registry loader, predictor, canary/shadow routing
│   ├── monitoring/          # PSI / KS drift detection and online feature buffer
│   └── pipelines/           # Train, evaluate, promote, and orchestrate stages
├── tests/                   # Unit and integration tests
├── docker/                  # Multi-stage API and training images
├── deploy/helm/             # Production Helm chart
├── deploy/k8s/              # Canary rollout and traffic-split manifests
├── infra/terraform/         # VPC, EKS, ECR, S3, IRSA modules
├── monitoring/              # Prometheus rules and Grafana dashboard
├── dvc.yaml                 # Reproducible pipeline stages
├── params.yaml              # Dataset, training, gate, and drift parameters
└── docker-compose.yml       # API, MLflow, Prometheus, Grafana
```

## Use case

The platform scores card transactions for fraud risk. Each request includes amount, hour, merchant category, distance from home, recent velocity, international flag, card-present flag, and account age. The model returns a fraud probability, a binary decision, and a `low` / `medium` / `high` risk label.

Training data is generated locally with a fixed seed, so CI and laptops do not download external datasets.

## Quickstart: local Python

```bash
make setup
source .venv/bin/activate
make train
make serve
```

Sample scoring request:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/v1/model/info

curl -s http://127.0.0.1:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn-demo-1",
    "amount": 240.50,
    "hour_of_day": 23,
    "merchant_category": 9,
    "distance_from_home_km": 42.0,
    "txn_count_24h": 8,
    "avg_amount_7d": 55.0,
    "is_international": 1,
    "card_present": 0,
    "account_age_days": 21,
    "velocity_1h": 4
  }'
```

Batch scoring and canary/shadow headers:

```bash
curl -s http://127.0.0.1:8000/v1/predict/batch \
  -H "Content-Type: application/json" \
  -H "X-Model-Channel: shadow" \
  -d '{"transactions":[{"amount":18.0,"hour_of_day":11,"merchant_category":0,"distance_from_home_km":2.0,"txn_count_24h":1,"avg_amount_7d":22.0,"is_international":0,"card_present":1,"account_age_days":800,"velocity_1h":0}]}'

curl -s http://127.0.0.1:8000/metrics | head
```

`X-Model-Channel` accepts `production`, `canary`, `shadow`, or `auto`. When the header is omitted, `MLOPS_CANARY_TRAFFIC_PERCENT` controls a stable hash split.

## Quickstart: Docker Compose

```bash
make docker-up
```

| Service | URL |
| --- | --- |
| Inference API | http://localhost:8000 |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (`admin` / `admin`) |

The Grafana dashboard **MLOps Platform Overview** is provisioned automatically and shows RPS, p50/p95/p99 latency, error rate, prediction distribution, model version, and feature drift PSI.

## Kubernetes and Helm

```bash
make helm-lint
helm upgrade --install mlops-platform deploy/helm/mlops-platform \
  --namespace mlops-platform --create-namespace \
  -f deploy/helm/mlops-platform/values-staging.yaml
kubectl apply -k deploy/k8s
```

The chart deploys the inference API with startup/liveness/readiness probes, non-root security context, topology spread, HPA, PDB, NetworkPolicy, ServiceMonitor, and a drift CronJob. Staging and production overlays live in `values-staging.yaml` and `values-prod.yaml`. Canary traffic splitting is defined under `deploy/k8s/` with NGINX canary annotations and an Istio `VirtualService` (90/10).

## Terraform

```bash
make tf-validate
terraform -chdir=infra/terraform/environments/staging init
terraform -chdir=infra/terraform/environments/staging plan
```

Modules provision a VPC, EKS cluster with CPU and GPU node groups, ECR repositories, S3 buckets for MLflow and DVC artifacts, and IRSA roles. Remote state is configured per environment.

## Observability

Prometheus scrapes `/metrics` and evaluates alerts for:

- p95 latency above 500 ms
- 5xx rate above 5%
- pod crash looping
- feature PSI above 0.20

Online PSI gauges are updated from a rolling buffer of scored transactions compared with the training reference set. Offline jobs write `artifacts/reports/drift_report.json` with PSI and KS statistics per feature.

## CI/CD

- `ci.yml` runs Ruff, mypy, pytest with coverage, a pipeline smoke test, Docker builds, Helm lint/template, and Terraform fmt/validate.
- `cd.yml` builds and pushes GHCR images, deploys staging with Helm, and requires the `production` environment approval before the production rollout.
- `ml-retrain.yml` retrains on a weekly schedule or manual dispatch, evaluates drift, and enforces the promotion gate.

## Architecture decisions

- **Deterministic synthetic data** keeps training, tests, and image builds reproducible without external credentials.
- **Local artifact fallback** lets the API run out of the box when MLflow is not configured.
- **Promotion is gated** on ROC-AUC and F1 so a weaker candidate cannot replace production.
- **Canary and shadow routing** are header- and config-driven, which supports progressive delivery without changing clients.
- **PSI plus KS** covers both distribution shift magnitude and statistical significance.
- **Read-only, non-root containers** and NetworkPolicy defaults match a production Kubernetes posture.

## Development

```bash
make lint
make typecheck
make test
make drift
```

## License

MIT © André Araújo
