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
    p.add_argument("--model",help="Local three-way NLI model directory")
    args=p.parse_args()
    cases=[json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    result=evaluate_rag_batch(EvalBatch(cases=cases))
    result["case_identity"]={c["id"]:{"question":c["question"],"relevant_ids":sorted(c["relevant_ids"])} for c in cases}
    if args.model:
        from semantic_verifier import verify
        import re
        for case,row in zip(cases,result["cases"]):
            retrieved=set(case["retrieved_ids"])
            row["semantic_claims"]=[]
            for claim in re.split(r"(?<=[.!?])\s+|\n+",case["answer"]):
                if not claim.strip(): continue
                evidence=[]
                for doc in case["documents"]:
                    for sentence in re.split(r"(?<=[.!?])\s+|\n+",doc["text"]):
                        if sentence.strip():
                            scores=verify(sentence,claim,args.model)["scores"]
                            evidence.append({"document_id":doc["id"],"span":sentence,"retrieved":doc["id"] in retrieved,"scores":scores})
                row["semantic_claims"].append({"claim":claim,"evidence":evidence})
        result["semantic_method"]="Uncalibrated local NLI sentence-pair scores; no automatic pass verdict."
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    if args.baseline:
        old=json.loads(args.baseline.read_text(encoding="utf-8"))
        if old.get("case_identity")!=result["case_identity"]:
            p.error("Baseline and candidate must have matching case identities")
        prior={c["id"]:c for c in old["cases"]}
        regressions=[c["id"] for c in result["cases"] if c["recall"]<prior[c["id"]]["recall"] ]
        from regression_stats import paired_review
        stats=paired_review(old,result)
        print(json.dumps({"regressions":regressions,"paired_review":stats}))
        return int(bool(regressions) or (stats["p_value"]<0.05 and len(stats["declined"])>len(stats["improved"])))
    print(json.dumps(result["aggregate"]))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
