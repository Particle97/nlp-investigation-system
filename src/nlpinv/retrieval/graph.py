"""Entity / relation graph retriever (relationship queries: "who operates X", "what is Hornsea 2 connected to").

Graph (built in memory from the corpus on every load, a few seconds; nothing is persisted)
  node   canonical entity key = the entity's `norm` (aliases and project names resolved by T04: US/USA, Orsted/Ørsted ...).
         Joins use `norm`, never the surface text. Only labels in `retrieval.graph.labels` become nodes (no dates/quantities).
  edge   a relation triple (head, rel, tail) extracted by T04 relations (owns, operates, develops, connected_to, located_in,
         capacity). Edges are undirected for expansion; the relation type is kept for filtering.
  chunk  linked to every node it mentions. Entities of text chunks are the stored ones; CSV/JSON row chunks store none, so
         `enrich.ner.entities_of(chunk, doc, cfg)` derives them from chunk metadata at read time.

Search
  1. link the query to nodes: longest-match of folded word n-grams against the node names, the configured aliases and the
     project gazetteer. Short keys (<= 3 characters, e.g. "us", "uk") only match when written upper-case in the query; table
     nodes that are also ordinary words ("Marine", `case_sensitive`) only when capitalised ("marine environment" is not).
  2. relation cue words in the query ("operates", "owned", "connected", "where", "capacity") select the relation types asked for.
  3. score(chunk) = entity_weight * sum(idf of the query entities it mentions)
                  + relation_weight * (number of query entities that are head/tail of a triple stored in the chunk,
                                       only triples of the asked types when the query names one)
                  + neighbour_weight * hop_decay^(hop-1) * sum(idf of entities linked to a query entity by an edge, up to `hops`),
     and CSV/JSON row chunks are multiplied by `tabular_weight` so that one-row-per-country tables do not flood the ties.
  Known limit: T04 found few triples (owns/develops 6 each, no operates / connected_to), so most relational queries fall back
  to entity co-occurrence plus the relations that exist.
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict

import numpy as np

from ..enrich import ner
from .base import TABULAR, Corpus, Retriever, top_positions

log = logging.getLogger("nlpinv.retrieval.graph")
_WORD = re.compile(r"[A-Za-z0-9]+")
# URLs, e-mail addresses and bare domains: 'irena.org' or 'nrel.gov' would otherwise count as lower-case uses of IRENA / NREL
_URLISH = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|gov|eu|net|edu|int|uk|de|io)\b\S*")


class GraphRetriever(Retriever):
    name = "graph"

    def __init__(self, corpus: Corpus, cfg: dict):
        super().__init__(corpus, cfg)
        self.gc = cfg["retrieval"]["graph"]
        self.rows = np.zeros(0, dtype=np.int64)
        self._ids: list[str] = []

    @property
    def ids(self) -> list[str]:
        return self._ids

    # ---- build -------------------------------------------------------------
    def sync(self, save: bool = False) -> dict:
        c, cfg = self.corpus, self.cfg
        labels = set(self.gc["labels"])
        stop = {ner.fold(s) for s in cfg["enrich"]["ner"].get("stop_entities", [])}
        ent_rows: dict[str, list[int]] = defaultdict(list)
        label_of: dict[str, str] = {}
        for i, raw in enumerate(c.raw):
            seen = set()
            for e in ner.entities_of(raw, c.doc_of(i), cfg):
                if e["label"] not in labels:
                    continue
                norm = e.get("norm") or ner.canonical(e["text"], e["label"], cfg)
                if norm in seen or ner.fold(norm) in stop or len(ner.fold(norm)) < 2:
                    continue
                seen.add(norm)
                ent_rows[norm].append(i)
                label_of.setdefault(norm, e["label"])
        self.generic = self._generic_nodes(ent_rows)
        for k in self.generic:
            del ent_rows[k]
        self.ent_rows = {k: np.array(v, dtype=np.int64) for k, v in ent_rows.items()}
        self.label_of = label_of
        n = max(len(c), 1)
        self.idf = {k: float(np.log(1.0 + n / len(v))) for k, v in self.ent_rows.items()}

        # relation triples stored in chunks -> adjacency + per-entity triple index
        self.adj: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))  # entity -> neighbour -> {rel}
        self.triples: dict[str, list[tuple[int, str]]] = defaultdict(list)                # entity -> [(row, rel)]
        n_tri = 0
        for i, raw in enumerate(c.raw):
            for r in raw.get("relations") or []:
                h, t, rel = r["head"], r["tail"], r["rel"]
                n_tri += 1
                for a, b in ((h, t), (t, h)):
                    if a in self.ent_rows:
                        self.triples[a].append((i, rel))
                        if b in self.ent_rows and a != b:
                            self.adj[a][b].add(rel)
        self.tabular = np.isin(c.fmts, list(TABULAR))
        self._build_gazetteer()
        self._ids = list(c.chunk_ids)
        self.attach(c)
        stats = {"entities": len(self.ent_rows), "dropped_generic": len(self.generic), "triples": n_tri,
                 "linked_entities": len(self.adj)}
        log.info("graph: %s", stats)
        return stats

    def _generic_nodes(self, ent_rows: dict[str, list[int]]) -> set[str]:
        """Nodes that are common words the NER mis-tagged ("Capacity", "Lease", "Solar", "Project"): in the text documents their
        exact-case spelling is a small share of all case-insensitive occurrences (they are mostly written in lower case),
        whereas real names ("Hornsea 2", "Orsted", "Germany") keep their capitals (URLs and domains are removed before
        counting, so 'irena.org' is not a lower-case use of IRENA). Their idf is huge (rare as *entities*),
        so they would otherwise dominate the ranking. Only nodes mentioned in text docs are judged: table-derived nodes
        (CSV group keys) have no running text to judge by and are kept."""
        c, gc = self.corpus, self.gc
        text_rows = [i for i in range(len(c)) if c.fmts[i] not in TABULAR]
        blob = _URLISH.sub(" ", "\n".join(c.texts[i] for i in text_rows))
        low = blob.lower()
        words = Counter(re.findall(r"\w+", blob))           # case-sensitive whole-word counts (single-token nodes)
        words_low = Counter(re.findall(r"\w+", low))
        curated = set(ner.alias_map(self.cfg).values()) | set(self.cfg["enrich"]["projects"])  # hand-maintained names are kept
        is_text = set(text_rows)
        out, self.case_sensitive = set(), set()
        word_ratio = gc.get("min_case_ratio_word", gc["min_case_ratio"])
        for norm, rows in ent_rows.items():
            if norm in curated:
                continue
            single = norm.isalpha() and not norm.isupper()      # one ordinary word, not an acronym
            if " " in norm or not norm.replace("_", "").isalnum():   # phrases: substring counts are safe enough
                ci, exact = low.count(norm.lower()), blob.count(norm)
            else:
                ci, exact = words_low[norm.lower()], words[norm]
            if ci < gc["case_min_count"]:
                continue
            common_word = single and exact / ci < word_ratio
            if not any(r in is_text for r in rows):
                if common_word:                                  # table-derived node that is also an ordinary word
                    self.case_sensitive.add(norm)
                continue
            if exact / ci < gc["min_case_ratio"] or common_word:
                out.add(norm)
        return out

    def _build_gazetteer(self):
        cfg = self.cfg
        gaz: dict[str, str] = {}
        self.cs_keys = {ner.fold(n) for n in getattr(self, "case_sensitive", set())}
        for norm in self.ent_rows:
            gaz.setdefault(ner.fold(norm), norm)
        for key, canon in ner.alias_map(cfg).items():
            if canon in self.ent_rows:
                gaz[key] = canon
        for canon, aliases in cfg["enrich"]["projects"].items():
            if canon in self.ent_rows:
                for a in aliases:
                    gaz[ner.fold(a)] = canon
        self.gaz = gaz
        self.max_n = max((k.count(" ") + 1 for k in gaz), default=1)
        cues = self.gc["relation_cues"]
        self.cue = {ner.fold(w): rel for rel, ws in cues.items() for w in ws}

    # ---- query analysis ------------------------------------------------------
    def link_entities(self, query: str) -> list[str]:
        """Graph nodes mentioned in the query (longest match first, left to right)."""
        out = []
        for node, _, _ in self.link_spans(query):
            if node not in out:
                out.append(node)
        return out

    def link_spans(self, query: str) -> list[tuple[str, int, int]]:
        """(node, first word, end word) for every mention; word positions index `_WORD` tokens of the ASCII-folded query."""
        orig = _WORD.findall(ner.ascii_fold(query))  # fold first: 'Ørsted' must not split into 'rsted'
        folded = [ner.fold(w) for w in orig]
        out, i = [], 0
        while i < len(orig):
            hit = None
            for n in range(min(self.max_n, len(orig) - i), 0, -1):
                key = " ".join(folded[i:i + n])
                words = orig[i:i + n]
                if key in self.gaz and (len(key) > 3 or all(w.isupper() or any(ch.isdigit() for ch in w) for w in words)) \
                        and (key not in self.cs_keys or words[0][:1].isupper()):
                    hit = (self.gaz[key], n)
                    break
            if hit:
                out.append((hit[0], i, i + hit[1]))
                i += hit[1]
            else:
                i += 1
        return out

    def asked_relations(self, query: str) -> set[str]:
        return {self.cue[w] for w in (ner.fold(x) for x in _WORD.findall(ner.ascii_fold(query))) if w in self.cue}

    # ---- search ----------------------------------------------------------------
    def score(self, query: str) -> np.ndarray:
        gc = self.gc
        scores = np.zeros(len(self._ids), dtype=np.float64)
        qents = self.link_entities(query)
        if not qents:
            return scores
        asked = self.asked_relations(query)
        for e in qents:
            scores[self.ent_rows[e]] += gc["entity_weight"] * self.idf[e]
            rows = {r for r, rel in self.triples.get(e, []) if not asked or rel in asked}
            if rows:
                scores[list(rows)] += gc["relation_weight"]
        seen, frontier = set(qents), list(qents)
        for hop in range(1, int(gc["hops"]) + 1):
            nxt = []
            w = gc["neighbour_weight"] * gc["hop_decay"] ** (hop - 1)
            for e in frontier:
                for nb, rels in self.adj.get(e, {}).items():
                    if nb in seen or (asked and not (rels & asked)):
                        continue
                    seen.add(nb)
                    nxt.append(nb)
                    scores[self.ent_rows[nb]] += w * self.idf[nb]
            frontier = nxt
        scores[self.tabular] *= gc["tabular_weight"]
        return scores

    def _candidates(self, query: str, pool: int, keep: np.ndarray):
        return top_positions(self.score(query), keep, pool)

    def explain(self, query: str) -> dict:
        """What the retriever understood: linked nodes, asked relation types, 1-hop neighbours."""
        q = self.link_entities(query)
        return {"entities": q, "relations": sorted(self.asked_relations(query)),
                "neighbours": {e: {nb: sorted(r) for nb, r in self.adj.get(e, {}).items()} for e in q}}
