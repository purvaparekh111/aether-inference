# Aether — RAG investigation

A prototype for labeled retrieval evaluation, evidence diagnostics and case-level regression comparison.

## Quickstart
```sh
pip install -r requirements.txt
uvicorn app:app --port 8000
```
Open http://localhost:8000/. The Lens sample is synthetic rank space, not embedding geometry.

## Offline evaluation
```sh
python rag_cli.py cases.jsonl --output baseline.json
python rag_cli.py candidate.jsonl --baseline baseline.json --output candidate.json
```
The gate exits nonzero on a recall decline or newly flagged answer. Cases must have matching IDs, questions and relevance labels. This is a strict heuristic gate, not a statistical significance test.

Each JSONL row contains id, question, answer, documents (id and text), retrieved_ids in rank order, relevant_ids (human labels), and cited_ids.

## Limitations
Answer checks use lexical overlap and numeric matching, not semantic entailment. The hosted evaluation sends data to the server; do not submit confidential data. The CLI evaluates locally without an external model. Browser semantic verification, calibrated accuracy and exact embedding geometry are future work. Legacy inference demos remain at /workspace.
