"""Run against a local Aether instance. Synthetic example; no paid API."""
import argparse
import json
from urllib.request import Request, urlopen

def diagnose(question, answer, evidence, cited_ids, base_url="http://127.0.0.1:8000"):
    payload = dict(question=question, answer=answer, evidence=evidence, cited_ids=cited_ids)
    request = Request(base_url.rstrip("/") + "/diagnose", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=15) as response:
        return json.load(response)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    result = diagnose("What is the refund period?", "The refund period is 90 days.", [{"id":"policy","text":"The refund period is 30 days."}], ["policy"], args.base_url)
    print(json.dumps(result, indent=2))
