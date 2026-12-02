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
