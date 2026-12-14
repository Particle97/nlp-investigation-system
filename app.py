"""Streamlit UI (T12): upload -> incremental ingest, ask, 5-section answer with citations, trace, strategy comparison.

    streamlit run app.py                                        # main data (config.yaml)
    streamlit run app.py -- --config data/app_sandbox/config.yaml   # a copy of the data (python -m nlpinv.app_support sandbox ...)

All tunables come from the config file; the sidebar shows which data folders are in use.
"""
from __future__ import annotations

import argparse
import html
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from nlpinv import app_support as A

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ARGS, _ = ap.parse_known_args(sys.argv[1:])
CONFIG = ARGS.config

st.set_page_config(page_title="Multi-document investigation", layout="wide")


# ---- cached resources ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading config")
def get_cfg(path: str) -> dict:
    return A.load_app_config(path)


@st.cache_resource(show_spinner="Loading indexes and models (first time ~30 s)", max_entries=1)
def get_pipeline(path: str, llm: str):
    from nlpinv.models import release_llm
    from nlpinv.reasoning.answer import Pipeline
    release_llm()   # one pipeline and one LLM in memory at a time (6 GB GPU)
    return Pipeline.load(get_cfg(path), llm)


def reset_pipeline():
    get_pipeline.clear()
    for k in ("result", "compare", "pair"):
        st.session_state.pop(k, None)


cfg = get_cfg(CONFIG)
ENT_COLORS = {"QUANTITY": "#fde68a", "PERCENT": "#fde68a", "MONEY": "#fde68a", "DATE": "#bfdbfe", "ORG": "#bbf7d0",
              "LOC": "#fbcfe8", "GPE": "#fbcfe8", "PROJECT": "#ddd6fe", "PER": "#e5e7eb", "MISC": "#e5e7eb"}
KIND_HELP = {"genuine": "same subject, period and scope, values disagree: a real conflict",
             "period": "figures for different periods (not a contradiction)",
             "scope": "figures measure different things (e.g. offshore vs total)",
             "entity": "figures about different entities/regions",
             "terminology": "the same value written differently"}

# ---- sidebar: data, upload, build ---------------------------------------------------------------------------------
with st.sidebar:
    st.header("Data")
    p = cfg["paths"]
    st.caption(f"config: `{CONFIG}`  \nraw: `{p['raw']}`  \nindex: `{p['index']}`")
    llm_choice = st.radio("LLM", [cfg["models"]["llm"], cfg["models"]["llm_small"]], index=0,
                          help="config.yaml models.llm (default) or models.llm_small")

    st.subheader("Add documents")
    ups = st.file_uploader("PDF, HTML, CSV, JSON or TXT", type=[s.lstrip(".") for s in sorted(A.SUPPORTED)],
                           accept_multiple_files=True)
    if st.button("Ingest uploads", disabled=not ups, type="primary"):
        saved = []
        for u in ups or []:
            try:
                path, status = A.save_upload(u.name, u.getvalue(), p["raw"])
                saved.append(f"{path.name}: {status}")
            except ValueError as e:
                st.error(str(e))
        if saved:
            with st.spinner("Incremental build: ingest + enrichment + index sync (only new files)"):
                t = time.time()
                stats = A.ingest(cfg)
            st.session_state["build_log"] = {"saved": saved, "seconds": round(time.time() - t, 1),
                                             **{k: stats[k] for k in ("new", "changed", "removed", "skipped", "warnings",
                                                                      "docs", "chunks", "by_fmt")},
                                             "new_chunks": len(stats["added_ids"]),
                                             "first_new_chunks": stats["added_ids"][:5]}
            reset_pipeline()
    if st.button("Run incremental build", help="python -m nlpinv.ingest.build on these paths: processes only new or "
                                               "changed files, then syncs the indexes"):
        with st.spinner("Incremental build"):
            t = time.time()
            stats = A.ingest(cfg)
        st.session_state["build_log"] = {"seconds": round(time.time() - t, 1),
                                         **{k: stats[k] for k in ("new", "changed", "removed", "skipped", "warnings",
                                                                  "docs", "chunks", "by_fmt")},
                                         "new_chunks": len(stats["added_ids"])}
        if stats["added_ids"] or stats["removed_ids"]:
            reset_pipeline()
    if "build_log" in st.session_state:
        st.json(st.session_state["build_log"], expanded=False)

pipe = get_pipeline(CONFIG, llm_choice)
corpus = pipe.corpus


# ---- rendering helpers --------------------------------------------------------------------------------------------
def highlighted(text: str, ents: list[dict]) -> str:
    out = []
    for seg, lab in A.entity_segments(text, ents):
        s = html.escape(seg).replace("\n", "<br>")
        if lab:
            col = ENT_COLORS.get(lab, "#e5e7eb")
            s = f'<mark style="background:{col};padding:0 2px;border-radius:3px" title="{html.escape(lab)}">{s}' \
                f'<sub style="font-size:0.6em"> {html.escape(lab)}</sub></mark>'
        out.append(s)
    return "".join(out)


def entities(chunk_id: str) -> list[dict]:
    from nlpinv.enrich.ner import entities_of
    row = corpus.id2row.get(chunk_id)
    if row is None:
        return []
    raw = corpus.raw[row]
    return entities_of(raw, corpus.docs.get(raw["doc_id"], {}), cfg)


def show_source(cid: str, key: str):
    v = A.source_view(cid, corpus)
    with st.popover(cid):
        if v["missing"]:
            st.warning(f"{cid} is not in the current index")
            return
        st.markdown(f"**{v['doc_id']}** · {html.escape(v['title'] or '')}  \n"
                    f"date {v['date']} · {v['fmt']} · {v['doc_type']} · section *{v['section'] or '-'}* · "
                    f"period {v['period'] or '-'}")
        show_ents = st.checkbox("highlight entities (NER)", value=True, key=f"ner_{key}_{cid}")
        ents = entities(cid) if show_ents else []
        st.markdown(f'<div style="max-height:400px;overflow:auto;font-size:0.9em">{highlighted(v["text"], ents)}</div>',
                    unsafe_allow_html=True)


def claim_block(c: dict, key: str, extra: str = ""):
    st.markdown(f"- {html.escape(c['text'])}  " + (f"<span style='color:gray;font-size:0.85em'>{extra}</span>" if extra else ""),
                unsafe_allow_html=True)
    cols = st.columns(max(len(c["sources"]), 1) + 4)
    for i, s in enumerate(c["sources"]):
        with cols[i]:
            show_source(s, f"{key}_{i}")


def show_conflicts(items: list[dict], key: str):
    if not items:
        st.caption("No conflicting or differing figures found in the evidence.")
        return
    order = {"genuine": 0}
    for j, it in enumerate(sorted(items, key=lambda x: order.get(x["kind"], 1))):
        nli = (it.get("nli") or {}).get("contradiction")
        badge = "🔴 GENUINE" if it["kind"] == "genuine" else f"⚪ {it['kind']}"
        st.markdown(f"**{badge}** · {' vs '.join(it.get('values') or [])} · {html.escape(it['reason'])}"
                    + (f" · NLI contradiction {nli:.2f}" if nli is not None else "")
                    + (f"  \n*note: {html.escape(it['note'])}*" if it.get("note") else ""),
                    help=KIND_HELP.get(it["kind"]))
        for i, c in enumerate(it["claims"]):
            claim_block(c, f"{key}_c{j}_{i}")


# ---- main ---------------------------------------------------------------------------------------------------------
st.title("Multi-document investigation: renewable energy & grid transition")
st.caption(f"{len(corpus.docs)} documents · {len(corpus)} indexed chunks · top-k {cfg['retrieval']['top_k']} · "
           f"index {cfg['retrieval']['index_type']} · LLM {llm_choice}")

tab_ans, tab_trace, tab_cmp, tab_pair, tab_docs = st.tabs(
    ["Answer", "Trace (intent · NER · NLI)", "Compare strategies", "Contradiction check", "Documents"])

with tab_ans:
    q = st.text_input("Question", key="q", placeholder="e.g. Who operates Hornsea 2 and what is its capacity?")
    if st.button("Investigate", type="primary", disabled=not q):
        with st.spinner("Retrieving, generating, verifying"):
            t = time.time()
            ans = pipe.answer(q)
            from nlpinv.nlu.intent import predict
            try:
                ft = predict(q, cfg)
            except Exception as e:  # the fine-tuned model folder may be missing on a fresh clone
                ft = (f"unavailable: {e.__class__.__name__}", {})
        st.session_state["result"] = {"ans": ans, "view": A.answer_view(ans), "secs": round(time.time() - t, 1),
                                      "ft_intent": ft}
    res = st.session_state.get("result")
    if res:
        v = res["view"]
        st.caption(f"answered in {res['secs']} s" + (" · **abstained**" if v["abstained"] else ""))
        st.subheader("1. Supported facts")
        for i, c in enumerate(v["Supported facts"]):
            claim_block(c, f"sf{i}", f"entailment {c['confidence']:.2f}")
        if not v["Supported facts"]:
            st.caption("No statement passed verification.")
        st.subheader("2. Conflicting evidence")
        show_conflicts(v["Conflicting evidence"], "ce")
        st.subheader("3. Inferences")
        for i, c in enumerate(v["Inferences"]):
            claim_block(c, f"inf{i}", f"score {c['confidence']:.2f}")
        if not v["Inferences"]:
            st.caption("None.")
        st.subheader("4. Missing information")
        for m in v["Missing information"]:
            st.markdown(f"- {html.escape(m)}")
        if not v["Missing information"]:
            st.caption("None: every aspect of the question is covered by a verified statement.")
        st.subheader("5. Uncertainty")
        st.write(v["Uncertainty"] or "No uncertainty notes.")

with tab_trace:
    res = st.session_state.get("result")
    if not res:
        st.info("Ask a question in the Answer tab first.")
    else:
        tr = res["ans"].trace
        r0 = (tr.get("retrieval") or [{}])[0]
        st.subheader("Intent (T06 router / T07 fine-tuned classifier)")
        c1, c2 = st.columns(2)
        c1.metric("Router intent (used for routing)", r0.get("intent", "-"), help=f"source: {r0.get('intent_source')} "
                  f"(config retrieval.router.intent_source)")
        ft_label, ft_probs = res["ft_intent"]
        c2.metric("Fine-tuned classifier (T07)", ft_label)
        if ft_probs:
            c2.bar_chart(pd.Series(ft_probs, name="p"), height=160)
        st.write({"secondary": r0.get("secondary"), "weights": r0.get("weights"), "filters": r0.get("filters"),
                  "years": r0.get("years"), "fusion": r0.get("fusion")})
        st.markdown("**Query cues (rules + NER on the question)**")
        st.json(r0.get("cues", {}), expanded=False)

        st.subheader("Multi-hop (T08)")
        mh = tr.get("multihop", {})
        st.write({"detected": mh.get("detected"), "reasons": mh.get("reasons"), "decomposer": mh.get("decomposer"),
                  "fallback": mh.get("fallback"), "merge": mh.get("merge")})
        if mh.get("hops"):
            st.dataframe(pd.DataFrame([{"hop": h["hop"], "query": h["query"], "top": ", ".join(h["top"]), "ms": h["ms"]}
                                       for h in mh["hops"]]), hide_index=True, width="stretch")
        st.markdown("**Retrieval calls**")
        st.dataframe(pd.DataFrame([{"query": e.get("query"), "strategy": e.get("strategy"), "intent": e.get("intent"),
                                    "top": ", ".join(e.get("top", [])), "ms": e.get("ms_total")}
                                   for e in tr.get("retrieval", [])]), hide_index=True, width="stretch")

        st.subheader("Verifier (T10: numbers, NLI entailment, name/year grounding, coverage)")
        rows = A.verifier_rows(tr)
        if rows:
            df = pd.DataFrame(rows)
            keep = [c for c in ("round", "label", "entail", "contra", "inference", "sources", "claim") if c in df]
            st.dataframe(df[keep], hide_index=True, width="stretch")
        ver = tr.get("verification", {})
        cov = ver.get("coverage", {})
        st.write({"coverage": cov.get("score"), "threshold": ver.get("threshold"), "labels": ver.get("labels")})
        if cov.get("aspects"):
            st.dataframe(pd.DataFrame(cov["aspects"]), hide_index=True, width="stretch")
        if tr.get("retry"):
            st.write({"retry": tr["retry"]})

        st.subheader("Contradiction detection (T09: claims, pairs, NLI)")
        st.write(tr.get("contradictions", {}))

        st.subheader("Entities in the evidence (T04 NER)")
        ev = list(dict.fromkeys(i for r in tr.get("generation", {}).get("rounds", []) for i in r.get("evidence_ids", [])))
        for i, cid in enumerate(ev):
            with st.expander(cid):
                ents = entities(cid)
                st.markdown(f'<div style="font-size:0.9em">{highlighted(A.source_view(cid, corpus)["text"], ents)}</div>',
                            unsafe_allow_html=True)
                if ents:
                    st.dataframe(pd.DataFrame([{k: e.get(k) for k in ("text", "label", "norm", "value", "unit", "score")}
                                               for e in ents]), hide_index=True, width="stretch")
        st.subheader("Timings")
        st.write(tr.get("generation", {}).get("timings", {}))

with tab_cmp:
    cq = st.text_input("Query", key="cq", value=st.session_state.get("q", ""))
    k = st.number_input("top-k", 1, 20, int(cfg["retrieval"]["top_k"]))
    if st.button("Compare", disabled=not cq):
        st.session_state["compare"] = A.compare_strategies(pipe.router, cq, int(k))
    cmpr = st.session_state.get("compare")
    if cmpr:
        pl = cmpr["plan"]
        st.caption(f"router: intent **{pl['intent']}** ({pl['intent_source']}), weights {pl['weights']}, "
                   f"filters {pl['filters']}. ★ = found by 3+ strategies")
        cols = st.columns(len(cmpr["results"]))
        for col, (name, r) in zip(cols, cmpr["results"].items()):
            with col:
                st.markdown(f"**{A.COMPARE_LABELS[name]}**  \n<span style='color:gray'>{r['ms']} ms</span>",
                            unsafe_allow_html=True)
                for h in r["hits"]:
                    star = " ★" if cmpr["found_by"][h["chunk_id"]] >= 3 else ""
                    v = A.source_view(h["chunk_id"], corpus)
                    with st.expander(f"{h['rank']}. {h['chunk_id']}{star}"):
                        st.caption(f"score {h['score']} · {v.get('title', '')[:60]}")
                        st.write(v["text"][:700])

with tab_pair:
    st.caption("Run the T09 contradiction detector on evidence you choose. Either chunk ids (`P05#24, P11#40`: every claim "
               "pair the question selects) or two named claims (`P05#24|1,386 MW ; P11#40|1,386 GW`, as "
               "`python -m nlpinv.eval.contradiction_demo --pair`).")
    ids_text = st.text_input("Chunk ids, or two claims chunk|value separated by ;", key="pair_ids",
                             placeholder="P05#24, P11#40   or   P05#24|1,386 MW ; P11#40|1,386 GW")
    pq = st.text_input("Question (guides which claims are paired; chunk-id mode only)", key="pair_q")
    if st.button("Check", disabled=not ids_text):
        from nlpinv.reasoning.contradictions import to_items
        try:
            if "|" in ids_text:
                specs = [x.strip() for x in ids_text.split(";") if x.strip()]
                if len(specs) != 2:
                    raise ValueError("give exactly two claims: chunk|value ; chunk|value")
                r = A.pair_check(pipe.contra, corpus, *specs)
                ids = [s_.split("|")[0].strip() for s_ in specs]
            else:
                ids = [x.strip() for x in ids_text.split(",") if x.strip()]
                bad = [x for x in ids if x not in corpus.id2row]
                if bad:
                    raise ValueError(f"not in the index: {bad}")
                r = pipe.contra.run(pq or None, [pipe.chunk(i) for i in ids], corpus.docs)
            st.session_state["pair"] = {"items": to_items(r["findings"], float(cfg["contradictions"]["nli"]["threshold"])),
                                        "n_claims": r["n_claims"], "n_pairs": r["n_pairs"], "note": r["note"],
                                        "uncertainty": r["uncertainty"],
                                        "values": {i: A.claim_values(i, corpus, cfg) for i in dict.fromkeys(ids)}}
        except ValueError as e:
            st.error(str(e))
    pr = st.session_state.get("pair")
    if pr:
        st.caption(f"{pr['n_claims']} claims, {pr['n_pairs']} pairs compared. {pr['note'] or ''}")
        show_conflicts(A.conflict_view(pr["items"]), "pair")
        for u in pr["uncertainty"]:
            st.caption(u)
        with st.expander("Claims (values) found in these chunks"):
            st.write(pr["values"])

with tab_docs:
    docs = pd.DataFrame([{"doc_id": d, "title": m.get("title", ""), "fmt": m.get("fmt"), "date": m.get("date"),
                          "doc_type": m.get("doc_type"), "duplicate_of": m.get("duplicate_of")}
                         for d, m in corpus.docs.items()])
    st.dataframe(docs, hide_index=True, width="stretch")
    pick = st.text_input("Open a chunk by id", key="open_chunk", placeholder="H12#1")
    if pick:
        v = A.source_view(pick.strip(), corpus)
        if v["missing"]:
            st.warning("not in the index")
        else:
            st.markdown(f"**{v['doc_id']}** · {html.escape(v['title'] or '')} · section *{v['section'] or '-'}*")
            st.markdown(highlighted(v["text"], entities(v["chunk_id"])), unsafe_allow_html=True)
