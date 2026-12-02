# Aether Inference
Cloud-native inference-serving prototype with versioned demonstration models, request validation and Prometheus instrumentation.

## Run
`pip install -r requirements.txt` then `uvicorn app:app`. Open http://localhost:8000/docs. Run `pytest -q`.

## Architecture
HTTP client → FastAPI validation → versioned model registry → prediction response. Prometheus scrapes `/metrics/`.

## Scope
Fixed illustrative coefficients, not trained production models. Kubernetes, authentication, load testing and deployment rollback remain future work. No production performance claims.
