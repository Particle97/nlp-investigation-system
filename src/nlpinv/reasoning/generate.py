"""T10 grounded generation: a small local LLM (config models.llm / models.llm_small) writes the answer ONLY from numbered
evidence, one fact per line, each line citing the evidence it comes from ("[2]", "[1][3]").

pack_evidence   numbered evidence blocks "[n] (doc title, date) text", cut to fit generation.max_context_tokens (counted with
                the LLM's own tokenizer) and generation.per_chunk_tokens
build_prompt    fixed system prompt + one fictional worked example (no corpus, dev or test text) + the evidence + question
parse_output    lines -> (claim text, [evidence numbers]); a line without a valid citation is kept and marked uncited;
                "INSUFFICIENT" -> the model says the evidence does not answer
generate        greedy decoding (deterministic), returns text + token counts + seconds (latency for T11 / exam §G)
The LLM never writes conflicting evidence (T09 fills it), never decides support (verify.py does) and never does arithmetic
(derived values are computed in Python from verified claims: answer.derived_inferences).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

SYSTEM = (
    "You answer questions about energy reports using ONLY the numbered evidence given to you.\n"
    "Rules:\n"
    "- Write each fact on its own line, starting with '- '.\n"
    "- End every line with the number(s) of the evidence it comes from, in square brackets, e.g. [2] or [1][3].\n"
    "- Copy numbers, units and years exactly as they are written in the evidence. Do not convert or calculate.\n"
    "- Do not add anything that the evidence does not say. Do not explain your reasoning.\n"
    "- Write at most 5 lines, only facts that help answer the question.\n"
    "- If the evidence does not answer the question, write only: INSUFFICIENT"
)
# Fictional example (invented names and figures): shows the format, never the content of any corpus document.
EXAMPLE_EVIDENCE = (
    "[1] (Harbour Energy Review, 2031) The Northwind Bay wind farm has a capacity of 640 MW and 48 turbines.\n"
    "[2] (Coastline Statistics, 2032) Northwind Bay was commissioned in May 2031 by Tidewater Power."
)
EXAMPLE_QUESTION = "How large is Northwind Bay and when was it commissioned?"
EXAMPLE_ANSWER = ("- The Northwind Bay wind farm has a capacity of 640 MW. [1]\n"
                  "- Northwind Bay was commissioned in May 2031. [2]")

_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*(?P<body>.+?)\s*$")
_CITE = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")


@dataclass
class GenClaim:
    text: str
    cites: list[int]                 # evidence numbers as written (1-based)
    sources: list[str] = field(default_factory=list)   # chunk ids of the valid cites
    invalid_cites: list[int] = field(default_factory=list)


def _doc_label(doc: dict | None) -> str:
    if not doc:
        return ""
    t = (doc.get("title") or doc.get("doc_id") or "").replace("_", " ")
    return f"({t}{', ' + doc['date'][:7] if doc.get('date') else ''}) "


def pack_evidence(chunks: list[dict], docs: dict, count_tokens, max_tokens: int, per_chunk_tokens: int) -> tuple[str, list[str], list[str]]:
    """-> (evidence block, chunk ids in their [n] order, the text shown per chunk). Chunks are taken in rank order; each is
    cut to per_chunk_tokens; packing stops before max_tokens."""
    lines, ids, shown, used = [], [], [], 0
    for c in chunks:
        text = re.sub(r"\s+", " ", c["text"]).strip()
        if count_tokens(text) > per_chunk_tokens:
            words = text.split(" ")
            lo, hi = 1, len(words)
            while lo < hi:                       # longest word prefix within the per-chunk budget
                mid = (lo + hi + 1) // 2
                if count_tokens(" ".join(words[:mid])) <= per_chunk_tokens:
                    lo = mid
                else:
                    hi = mid - 1
            text = " ".join(words[:lo]) + " ..."
        block = f"[{len(ids) + 1}] {_doc_label(docs.get(c['doc_id']))}{text}"
        n = count_tokens(block)
        if used + n > max_tokens and ids:
            break
        lines.append(block); ids.append(c["chunk_id"]); shown.append(text); used += n
    return "\n".join(lines), ids, shown


def build_messages(question: str, evidence: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Evidence:\n{EXAMPLE_EVIDENCE}\n\nQuestion: {EXAMPLE_QUESTION}"},
            {"role": "assistant", "content": EXAMPLE_ANSWER},
            {"role": "user", "content": f"Evidence:\n{evidence}\n\nQuestion: {question}"}]


def parse_output(text: str, ids: list[str]) -> tuple[list[GenClaim], bool]:
    """Claims with their citations mapped to chunk ids; insufficient = the model wrote INSUFFICIENT and no fact."""
    claims = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        m = _LINE.match(raw)
        body = m.group("body") if m else raw.strip()
        if re.fullmatch(r"\W*INSUFFICIENT\W*", body, re.I):
            continue
        cites = [int(x) for g in _CITE.findall(body) for x in re.split(r"\s*[,;]\s*", g)]
        claim = re.sub(r"\s+", " ", _CITE.sub("", body)).strip(" .;") + "."
        if len(re.sub(r"\W", "", claim)) < 3:
            continue
        valid = [n for n in dict.fromkeys(cites) if 1 <= n <= len(ids)]
        claims.append(GenClaim(claim, cites, [ids[n - 1] for n in valid], [n for n in cites if n not in valid]))
    insufficient = not claims and bool(re.search(r"INSUFFICIENT", text, re.I))
    return claims, insufficient


def generate(llm_name: str, messages: list[dict], max_new_tokens: int) -> dict:
    """Greedy chat completion with the cached LLM (models.get_llm). -> {text, prompt_tokens, new_tokens, seconds}."""
    import torch
    from .. import models
    tok, model = models.get_llm(llm_name)
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new = out[0, enc["input_ids"].shape[1]:]
    return {"text": tok.decode(new, skip_special_tokens=True).strip(), "prompt_tokens": int(enc["input_ids"].shape[1]),
            "new_tokens": int(new.shape[0]), "seconds": round(dt, 3)}


def token_counter(llm_name: str):
    from .. import models
    tok, _ = models.get_llm(llm_name)
    return lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
