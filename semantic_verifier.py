"""Optional local NLI verifier. No hosted inference or API key.
Model weights must be installed locally before use.
"""
import argparse
import json

def verify(premise, hypothesis, model_path):
    from transformers import pipeline
    classifier=pipeline("text-classification",model=model_path,tokenizer=model_path,device=-1,local_files_only=True)
    labels={str(v).lower() for v in classifier.model.config.id2label.values()}
    if not {"entailment","neutral","contradiction"}<=labels:
        raise ValueError("Model must expose explicit three-way NLI labels")
    result=classifier({"text":premise,"text_pair":hypothesis},top_k=None,truncation=True)
    if result and isinstance(result[0],list):
        result=result[0]
    return {"scores":{r["label"].lower():float(r["score"]) for r in result},"model":model_path,"method":"Local NLI; predictions are not calibrated proof."}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--premise",required=True)
    p.add_argument("--claim",required=True)
    a=p.parse_args()
    print(json.dumps(verify(a.premise,a.claim,a.model),indent=2))
