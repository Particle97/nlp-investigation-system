JSONL, one query per line. `test.jsonl` (>=50) is never used for tuning; `dev.jsonl` (~15) is for tuning.
{"id":"q001","type":"exact|semantic|temporal|relational|multihop|conflict|missing","question":"...","answer":"...","evidence":["doc_id#chunk or doc_id + quote"],"answerable":true,"notes":""}
`verifier_claims.jsonl`: {"claim":"...","evidence_chunk_ids":[...],"label":"supported|unsupported|contradicted"}
