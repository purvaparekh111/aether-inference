"""Small synthetic NLI smoke benchmark, not a representative accuracy study."""
import argparse
import json
from semantic_verifier import verify

CASES=[
("Refunds are available for 30 days.","Refunds are available for 30 days.","entailment"),
("Refunds are available for 30 days.","Refunds are available for 90 days.","contradiction"),
("Refunds are not available.","Refunds are available.","contradiction"),
("The product ships in five days.","Refunds are available.","neutral"),
("Customers may return items within a month.","Customers can return items.","entailment"),
("The fee is 1,000 dollars.","The fee is 1000 dollars.","entailment"),
("Only administrators can publish.","All users can publish.","contradiction"),
("The policy describes shipping.","The policy expires tomorrow.","neutral"),
]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    args=p.parse_args()
    rows=[]
    for premise,claim,gold in CASES:
        scores=verify(premise,claim,args.model)["scores"]
        pred=max(scores,key=scores.get)
        rows.append(dict(premise=premise,claim=claim,gold=gold,prediction=pred,scores=scores))
    print(json.dumps({"accuracy":sum(r["gold"]==r["prediction"] for r in rows)/len(rows),"count":len(rows),"rows":rows,"limitation":"Eight hand-authored synthetic cases; not a representative benchmark."},indent=2))
if __name__=="__main__":
    main()
