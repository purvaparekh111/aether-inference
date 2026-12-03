"""Exact paired test for binary heuristic review transitions."""
from math import comb

def paired_review(baseline, candidate):
    a={r["id"]:r for r in baseline["cases"]}
    b={r["id"]:r for r in candidate["cases"]}
    if set(a)!=set(b) or baseline.get("case_identity")!=candidate.get("case_identity") or not baseline.get("case_identity"):
        raise ValueError("Matching case identities required")
    improved=[i for i in a if a[i]["answer_review"] and not b[i]["answer_review"]]
    declined=[i for i in a if not a[i]["answer_review"] and b[i]["answer_review"]]
    n=len(improved)+len(declined)
    p=min(1.0,2*sum(comb(n,j)/2**n for j in range(min(len(improved),len(declined))+1))) if n else 1.0
    return {"improved":improved,"declined":declined,"p_value":p,"method":"Exact McNemar test on heuristic review flags, not semantic correctness"}
