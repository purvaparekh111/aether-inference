from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, make_asgi_app
import math
import os
from cache import PredictionCache

cache = PredictionCache() if os.getenv('REDIS_URL') else None

app = FastAPI(title="Aether Inference")
requests = Counter("inference_requests_total", "Inference requests", ["version"])
latency = Histogram("inference_duration_seconds", "Inference duration")
app.mount("/metrics", make_asgi_app())
MODELS = {"v1": (0.5, -0.2), "v2": (0.7, -0.3)}

class Prediction(BaseModel):
    features: list[float] = Field(min_length=2, max_length=2)
    version: str = "v1"

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/models")
def models():
    return {"versions": list(MODELS)}

@app.post("/predict")
def predict(body: Prediction):
    if body.version not in MODELS:
        raise HTTPException(404, "Unknown model version")
    if not all(math.isfinite(x) and abs(x) <= 1e6 for x in body.features):
        raise HTTPException(422, "Features must be finite and bounded")
    with latency.time():
        requests.labels(body.version).inc()
        key = cache.key(body.version, body.features) if cache else None
        if cache:
            hit = cache.get(key)
            if hit is not None:
                return hit
        z = sum(x*w for x,w in zip(body.features, MODELS[body.version]))
        score = 1/(1+math.exp(-max(-700,min(700,z))))
        result = {"version": body.version, "score": score}
        if cache:
            cache.put(key, result)
        return result

from pathlib import Path
from fastapi.responses import FileResponse

@app.get('/dashboard', include_in_schema=False)
def dashboard():
    return FileResponse(Path(__file__).with_name('dashboard.html'))
