# Aether Inference
Cloud-native inference-serving prototype with versioned demonstration models, request validation and Prometheus instrumentation.

## Run
`pip install -r requirements.txt` then `uvicorn app:app`. Open http://localhost:8000/docs. Run `pytest -q`.

## Architecture
HTTP client → FastAPI validation → versioned model registry → prediction response. Prometheus scrapes `/metrics/`.

## Scope
Fixed illustrative coefficients, not trained production models. Kubernetes, authentication, load testing and deployment rollback remain future work. No production performance claims.

## Free local stack
Run `docker compose up --build` for API, Redis, Prometheus and Grafana. Configure Grafana's Prometheus data source as `http://prometheus:9090`. Redis is optional outside Compose and fails open. For local Kubernetes use `kind create cluster`, `docker build -t aether:local .`, `kind load docker-image aether:local`, then `kubectl apply -f k8s/deployment.yaml`. HPA requires metrics-server. Terraform in infra/ is an optional AWS reference only; do not apply for a zero-cost setup. Run `python benchmark.py` against the local API to obtain actual results.

## Interactive demo
Open http://localhost:8000/dashboard after starting the API. The dashboard submits real requests and displays response data and client-observed latency. No external services required.

## Integrate a RAG application

Start Aether locally with `uvicorn app:app --port 8000`, then run `python examples/diagnose_rag.py`. The example uses only Python's standard library and synthetic data. Import the diagnose function to submit your application's question, generated answer, retrieved documents (id and text), and cited IDs. The response contains claim-level lexical and numeric flags and an abstention suggestion. These are heuristics, not semantic verification. Keep confidential traces local; do not submit secrets or customer data to the public demo.
