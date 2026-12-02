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

import hashlib
import time
from typing import Literal

class Experiment(BaseModel):
    samples: list[list[float]] = Field(min_length=1, max_length=100)
    stable: Literal["v1","v2"] = "v1"
    canary_percent: int = Field(default=20, ge=0, le=100)
    tolerance: float = Field(default=0.05, ge=0, le=1)

def evaluate(features, version):
    z = sum(x*w for x,w in zip(features, MODELS[version]))
    return 1/(1+math.exp(-max(-700,min(700,z))))

@app.post("/experiment")
def experiment(body: Experiment):
    if any(len(f)!=2 or not all(math.isfinite(x) and abs(x)<=1e6 for x in f) for f in body.samples):
        raise HTTPException(422,"Each sample requires two finite bounded features")
    candidate = "v2" if body.stable=="v1" else "v1"
    rows=[]
    for i,f in enumerate(body.samples):
        bucket=int(hashlib.sha256(str(i).encode()).hexdigest()[:8],16)%100
        routed=candidate if bucket<body.canary_percent else body.stable
        start=time.perf_counter()
        stable_score=evaluate(f,body.stable)
        candidate_score=evaluate(f,candidate)
        delta=abs(stable_score-candidate_score)
        rows.append({"index":i,"features":f,"routed":routed,"stable_score":stable_score,"candidate_score":candidate_score,"delta":delta,"breach":delta>body.tolerance,"compute_us":(time.perf_counter()-start)*1e6})
    breaches=sum(x["breach"] for x in rows)
    return {"stable":body.stable,"candidate":candidate,"samples":len(rows),"candidate_routed":sum(x["routed"]==candidate for x in rows),"breaches":breaches,"mean_delta":sum(x["delta"] for x in rows)/len(rows),"recommendation":"hold" if breaches else "eligible_for_review","rows":rows}
