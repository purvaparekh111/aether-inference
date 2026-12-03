"""Local labeled RAG evaluation and recall regression gate."""
import argparse
import json
from pathlib import Path
from app import EvalBatch, evaluate_rag_batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("--output",type=Path,default=Path("run.json"))
    p.add_argument("--baseline",type=Path)
    args=p.parse_args()
    cases=[json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    result=evaluate_rag_batch(EvalBatch(cases=cases))
    result["case_identity"]={c["id"]:{"question":c["question"],"relevant_ids":sorted(c["relevant_ids"])} for c in cases}
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    if args.baseline:
        old=json.loads(args.baseline.read_text(encoding="utf-8"))
        if old.get("case_identity")!=result["case_identity"]:
            p.error("Baseline and candidate must have matching case identities")
        prior={c["id"]:c for c in old["cases"]}
        regressions=[c["id"] for c in result["cases"] if c["recall"]<prior[c["id"]]["recall"] or (c["answer_review"] and not prior[c["id"]]["answer_review"])]
        print(json.dumps({"regressions":regressions}))
        return int(bool(regressions))
    print(json.dumps(result["aggregate"]))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
