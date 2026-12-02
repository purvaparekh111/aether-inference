"""Measure actual HTTP latency; run against a local instance."""
import argparse
import concurrent.futures
import json
import time
import httpx

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000/predict")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.requests < 1 or a.workers < 1:
        p.error("positive requests and workers required")
    with httpx.Client(timeout=10) as client:
        def request(_):
            start = time.perf_counter()
            try:
                r = client.post(a.url, json={"features":[1,2]})
                return (time.perf_counter()-start)*1000, r.is_success
            except httpx.HTTPError:
                return (time.perf_counter()-start)*1000, False
        start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            results = list(pool.map(request, range(a.requests)))
        elapsed = time.perf_counter()-start
    ok = sorted(t for t,s in results if s)
    print(json.dumps({"requests":a.requests,"successful":len(ok),
        "errors":a.requests-len(ok),"successful_rps":len(ok)/elapsed,
        "p95_success_ms":ok[max(0, (95*len(ok)+99)//100-1)] if ok else None}, indent=2))

if __name__ == "__main__":
    main()
