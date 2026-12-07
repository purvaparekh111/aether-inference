from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, make_asgi_app
import math
import os
from cache import PredictionCache

cache = PredictionCache() if os.getenv('REDIS_URL') else None

app = FastAPI(title="Aether RAG Evaluation")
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

@app.get("/models", include_in_schema=False)
def models():
    return {"versions": list(MODELS)}

@app.post("/predict", include_in_schema=False)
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
from fastapi.responses import FileResponse, JSONResponse


class RequestBodyLimit:
    def __init__(self, app, limit=1_048_576):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        length = dict(scope["headers"]).get(b"content-length")
        if length and length.isdigit():
            significant = length.lstrip(b"0") or b"0"
            if len(significant) > 7 or int(significant) > self.limit:
                return await JSONResponse({"detail": "Request exceeds 1 MiB."}, 413)(scope, receive, send)

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.limit:
                return await JSONResponse({"detail": "Request exceeds 1 MiB."}, 413)(scope, receive, send)
            body.extend(chunk)
            if not message.get("more_body"):
                break

        async def replay():
            nonlocal body
            if body is None:
                return await receive()
            buffered = bytes(body)
            body = None
            return {"type": "http.request", "body": buffered, "more_body": False}

        return await self.app(scope, replay, send)


app.add_middleware(RequestBodyLimit)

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

@app.post("/experiment", include_in_schema=False)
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

class Evidence(BaseModel):
    id: str = Field(min_length=1,max_length=80)
    text: str = Field(min_length=1,max_length=4000)

class Diagnosis(BaseModel):
    question: str = Field(min_length=1,max_length=1000)
    answer: str = Field(min_length=1,max_length=4000)
    evidence: list[Evidence] = Field(max_length=20)
    cited_ids: list[str] = Field(default_factory=list,max_length=20)

import re
def tokens(s):
    return set(re.findall(r"[a-z0-9]+",s.lower()))-{"the","a","an","is","are","of","to","and","in","for","it","that","was","with"}

@app.post("/diagnose")
def diagnose(body: Diagnosis):
    sources={e.id:e.text for e in body.evidence}
    if len(sources)!=len(body.evidence):
        raise HTTPException(422,"Evidence IDs must be unique")
    missing=[i for i in body.cited_ids if i not in sources]
    selected=[sources[i] for i in body.cited_ids if i in sources]
    sentences=[x.strip() for doc in selected for x in re.split(r"(?<=[.!?])\s+|\n+",doc) if x.strip()]
    claims=[x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+",body.answer) if x.strip()]
    def nums(text):
        return set(re.findall(r"\b\d+(?:\.\d+)?\b",re.sub(r"(?<=\d),(?=\d{3}\b)","",text)))
    def polarity(text):
        return bool(re.search(r"\b(?:not|no|never|only|except)\b",text,re.I))
    findings=[]
    for claim in claims:
        words=tokens(claim)
        ranked=sorted(sentences,key=lambda x:len(words & tokens(x)),reverse=True)
        best=ranked[0] if ranked else ""
        overlap=len(words & tokens(best))/max(1,len(words))
        topic={w for w in words if not w.isdigit() and w not in {"day","days","month","months","year","years","hour","hours"}}
        contextual=[x for x in ranked if len(topic & tokens(x))/max(1,len(topic))>=.5] if topic else ranked[:1]
        absent=nums(claim)-set().union(*(nums(x) for x in contextual))
        mismatch=bool(best and polarity(claim)!=polarity(best))
        findings.append({"claim":claim,"lexical_coverage":round(overlap,3),"unmatched_numbers":sorted(absent),"polarity_mismatch":mismatch,"flag":overlap<.55 or bool(absent) or mismatch})
    issues=[]
    if not sources: issues.append("No retrieval evidence supplied")
    if not body.cited_ids: issues.append("Answer has no source citations")
    if missing: issues.append("Unknown citation IDs: "+", ".join(missing))
    if any(f["flag"] for f in findings): issues.append("Potential unsupported claims require review")
    safe=not issues
    return {"status":"review" if issues else "no_heuristic_flags","issues":issues,"claims":findings,"recovery":{"action":"retain_answer" if safe else "needs_review","answer":body.answer},"method":"Lexical and numeric evidence checks; not semantic entailment or proof of factual correctness."}

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

STATUS_SOURCES = {
    "OpenAI": "https://status.openai.com/api/v2/summary.json",
    "GitHub": "https://www.githubstatus.com/api/v2/summary.json",
    "Cloudflare": "https://www.cloudflarestatus.com/api/v2/summary.json",
    "Hugging Face": "https://status.huggingface.co/api/v2/summary.json",
}
def fetch_status(item):
    name,url=item
    started=time.perf_counter()
    try:
        req=urllib.request.Request(url,headers={"User-Agent":"AetherReliabilityDemo/1.0","Accept":"application/json"})
        with urllib.request.urlopen(req,timeout=5) as response:
            data=json.loads(response.read(2000000))
        incidents=[{"name":str(i.get("name",""))[:300],"status":i.get("status"),"impact":i.get("impact"),"updated_at":i.get("updated_at"),"url":i.get("shortlink")} for i in data.get("incidents",[])[:10]]
        return {"provider":name,"source":url,"status":data.get("status",{}).get("indicator","unknown"),"description":data.get("status",{}).get("description","Unknown"),"fetch_ms":round((time.perf_counter()-started)*1000),"incidents":incidents,"components":[{"name":c.get("name"),"status":c.get("status")} for c in data.get("components",[])[:30]]}
    except Exception:
        return {"provider":name,"source":url,"status":"unavailable","description":"Status feed could not be retrieved","fetch_ms":round((time.perf_counter()-started)*1000),"incidents":[],"components":[]}
@app.get("/observatory", include_in_schema=False)
def observatory():
    with ThreadPoolExecutor(max_workers=4) as pool:
        providers=list(pool.map(fetch_status,STATUS_SOURCES.items()))
    return {"observed_at":datetime.now(timezone.utc).isoformat(),"providers":providers,"method":"Public provider-reported status feeds. Fetch latency is not inference latency. Unavailable feeds do not establish an outage."}

class ReplayInput(BaseModel):
    question: str = Field(min_length=1,max_length=1000)
    answer: str = Field(min_length=1,max_length=4000)
    documents: list[Evidence] = Field(min_length=1,max_length=20)
    retrieved_ids: list[str] = Field(max_length=20)

@app.post("/replay")
def replay(body: ReplayInput):
    docs={d.id:d.text for d in body.documents}
    if len(docs)!=len(body.documents):
        raise HTTPException(422,"Document IDs must be unique")
    query=tokens(body.question)
    ranked=sorted([{"id":k,"text":v,"score":len(query & tokens(v))/max(1,len(query))} for k,v in docs.items()],key=lambda d:-d["score"])
    original=diagnose(Diagnosis(question=body.question,answer=body.answer,evidence=body.documents,cited_ids=body.retrieved_ids))
    best=ranked[0]
    candidate=best["text"] if best["score"]>0 else None
    missed=best["score"]>max((d["score"] for d in ranked if d["id"] in body.retrieved_ids),default=0)
    return {"original":original,"ranking":ranked,"retrieval_gap":missed,"candidate":candidate,"candidate_source":best["id"] if candidate else None,"method":"Lexical retrieval replay and verbatim evidence preview; not semantic verification or automatic repair."}

class HealthTrace(BaseModel):
    latency_ms: float = Field(ge=0,le=3600000,allow_inf_nan=False)
    success: bool
    evidence_flag: bool = False

class HealthBatch(BaseModel):
    traces: list[HealthTrace] = Field(min_length=1,max_length=500)
    latency_budget_ms: float = Field(gt=0,le=3600000,allow_inf_nan=False)

@app.post("/health-report", include_in_schema=False)
def health_report(body: HealthBatch):
    n=len(body.traces)
    latencies=sorted(t.latency_ms for t in body.traces)
    p95=latencies[math.ceil(.95*n)-1]
    failures=sum(not t.success for t in body.traces)
    flags=sum(t.evidence_flag for t in body.traces)
    slow=sum(t.latency_ms>body.latency_budget_ms for t in body.traces)
    score=round(100*(1-(.5*failures+.3*flags+.2*slow)/n))
    return {"samples":n,"score":score,"p95_ms":p95,"failure_rate":failures/n,"evidence_flag_rate":flags/n,"slow_rate":slow/n,"recommendations":[message for count,message in [(failures,"Inspect failed request traces."),(flags,"Review flagged answers against their evidence."),(slow,"Profile requests exceeding the latency budget.")] if count],"method":"Illustrative weighted score from submitted traces, not continuous monitoring or semantic verification."}

@app.get("/workspace", include_in_schema=False)
def workspace(): return FileResponse(Path(__file__).with_name("workspace.html"))

class EvalCase(BaseModel):
    id: str = Field(min_length=1,max_length=80)
    question: str = Field(min_length=1,max_length=1000)
    answer: str = Field(min_length=1,max_length=4000)
    documents: list[Evidence] = Field(min_length=1,max_length=20)
    retrieved_ids: list[str] = Field(max_length=20)
    relevant_ids: list[str] = Field(min_length=1,max_length=20)
    cited_ids: list[str] = Field(max_length=20)
class EvalBatch(BaseModel):
    cases: list[EvalCase] = Field(min_length=1,max_length=50)

@app.post("/evaluate")
def evaluate_rag_batch(body: EvalBatch):
    rows=[]
    if len({c.id for c in body.cases})!=len(body.cases):
        raise HTTPException(422,"Case IDs must be unique")
    for c in body.cases:
        ids={d.id for d in c.documents}
        if len(ids)!=len(c.documents) or not set(c.relevant_ids)<=ids or not set(c.retrieved_ids)<=ids or len(set(c.retrieved_ids))!=len(c.retrieved_ids):
            raise HTTPException(422,"Invalid document IDs or duplicate retrievals in "+c.id)
        relevant=set(c.relevant_ids)
        retrieved=set(c.retrieved_ids)
        hits=len(relevant & retrieved)
        precision=hits/max(1,len(retrieved))
        recall=hits/len(relevant)
        rr=next((1/(i+1) for i,v in enumerate(c.retrieved_ids) if v in relevant),0.0)
        diagnosis=diagnose(Diagnosis(question=c.question,answer=c.answer,evidence=[d for d in c.documents if d.id in retrieved],cited_ids=c.cited_ids))
        dcg=sum(1/math.log2(i+2) for i,v in enumerate(c.retrieved_ids) if v in relevant)
        ideal=sum(1/math.log2(i+2) for i in range(min(len(relevant),len(c.retrieved_ids))))
        flags=diagnosis["status"]=="review"
        rows.append({"id":c.id,"precision":precision,"recall":recall,"reciprocal_rank":rr,"ndcg":dcg/ideal if ideal else 0.0,"hit_rate":float(hits>0),"missing_relevant_ids":sorted(relevant-retrieved),"answer_review":flags,"diagnosis":diagnosis,"attribution":"retrieval_and_answer_review" if recall<1 and flags else "retrieval_gap" if recall<1 else "answer_review" if flags else "no_measured_issue"})
    return {"cases":rows,"aggregate":{k:sum(r[k] for r in rows)/len(rows) for k in ("precision","recall","reciprocal_rank","ndcg","hit_rate")},"method":"Retrieval metrics use human-supplied relevance labels. Answer checks are lexical and numeric heuristics. Attribution is a diagnostic hypothesis, not causal proof."}

studio_path = Path(__file__).with_name("studio")
app.mount("/studio-assets", StaticFiles(directory=studio_path), name="studio-assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(studio_path / "index.html")
