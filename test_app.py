from fastapi.testclient import TestClient
from app import app
client = TestClient(app)
def test_health():
    assert client.get("/health").json()["status"] == "ok"
def test_prediction():
    r = client.post("/predict", json={"features":[1,2]})
    assert r.status_code == 200 and 0 < r.json()["score"] < 1
def test_unknown():
    assert client.post("/predict", json={"features":[1,2], "version":"missing"}).status_code == 404
def test_invalid():
    assert client.post("/predict", json={"features":[1]}).status_code == 422

def test_health_report():
    r=client.post("/health-report",json={"traces":[{"latency_ms":240,"success":True},{"latency_ms":320,"success":True},{"latency_ms":1800,"success":False},{"latency_ms":420,"success":True,"evidence_flag":True}],"latency_budget_ms":1000})
    assert r.status_code==200
    d=r.json()
    assert d["score"]==75 and d["p95_ms"]==1800 and d["failure_rate"]==.25

def test_health_report_empty():
    assert client.post("/health-report",json={"traces":[],"latency_budget_ms":1000}).status_code==422

def test_replay_gap():
    r=client.post("/replay",json={"question":"What is the refund period?","answer":"Refund period is 90 days.","documents":[{"id":"shipping","text":"Shipping takes 5 days."},{"id":"refund","text":"Refund period is 30 days."}],"retrieved_ids":["shipping"]})
    assert r.status_code==200
    d=r.json()
    assert d["retrieval_gap"] and d["candidate_source"]=="refund"
    assert d["original"]["status"]=="review"

def test_replay_duplicate_ids():
    assert client.post("/replay",json={"question":"refund","answer":"30 days","documents":[{"id":"x","text":"refund"},{"id":"x","text":"shipping"}],"retrieved_ids":[]}).status_code==422

def test_diagnose_unknown_citation():
    r=client.post("/diagnose",json={"question":"Refund?","answer":"90 days.","evidence":[{"id":"policy","text":"30 days."}],"cited_ids":["missing"]})
    assert r.status_code==200 and r.json()["recovery"]["action"]=="needs_review"

def test_labeled_rag_eval():
    case={"id":"refund","question":"Refund period?","answer":"Refund period is 90 days.","documents":[{"id":"policy","text":"Refund period is 30 days."},{"id":"shipping","text":"Shipping takes 5 days."}],"retrieved_ids":["shipping","policy"],"relevant_ids":["policy"],"cited_ids":["policy"]}
    response=client.post("/evaluate",json={"cases":[case]})
    assert response.status_code==200
    row=response.json()["cases"][0]
    assert row["precision"]==0.5 and row["recall"]==1 and row["reciprocal_rank"]==0.5
    assert row["attribution"]=="answer_review"
    assert abs(row["ndcg"]-0.6309297536)<1e-8 and row["hit_rate"]==1
    case["retrieved_ids"]=["shipping"]
    row=client.post("/evaluate",json={"cases":[case]}).json()["cases"][0]
    assert row["recall"]==0 and row["attribution"]=="retrieval_and_answer_review"

def test_experiment_regression():
    assert client.post("/experiment",json={"samples":[[1,2]]}).status_code==200

def test_duplicate_evidence():
    assert client.post("/diagnose",json={"question":"refund","answer":"30 days","evidence":[{"id":"x","text":"30 days"},{"id":"x","text":"90 days"}],"cited_ids":["x"]}).status_code==422

def test_home_and_workspace():
    for path in ["/","/dashboard","/workspace","/docs"]:
        assert client.get(path).status_code==200

def test_negation_review():
    d=client.post("/diagnose",json={"question":"Refunds?","answer":"Refunds are allowed.","evidence":[{"id":"p","text":"Refunds are not allowed."}],"cited_ids":["p"]}).json()
    assert d["claims"][0]["polarity_mismatch"] and d["status"]=="review"
    assert d["recovery"]["answer"]=="Refunds are allowed."
def test_number_context():
    d=client.post("/diagnose",json={"question":"Refund window?","answer":"Refund window is 5 days.","evidence":[{"id":"p","text":"Refund window is 30 days. Shipping takes 5 days."}],"cited_ids":["p"]}).json()
    assert d["status"]=="review"


def test_bounded_requests():
    payload = b" " * (1_048_576 + 1)
    headers = {"content-type": "application/json"}
    assert client.post("/evaluate", content=payload, headers=headers).status_code == 413
    assert client.post("/evaluate", content=iter([payload[:600000], payload[600000:]]), headers=headers).status_code == 413
    assert client.post("/evaluate", json={"cases": []}).status_code == 422
