"""All comparison systems, built from config specs.

Each spec is a dict with ``name`` and ``type``; remaining keys are parameters.
A system is a callable ``qid -> (ranking, diagnostics)``. Lexical systems take
``hybrid: true`` to be fused (RRF) with the dense ranking, which is how every
expansion method is compared against the hybrid baseline on equal footing.

type            what it is                                         reference
--------------  -------------------------------------------------  --------------------------
bm25            BM25 on one lexical field                          Robertson & Zaragoza 2009
lexical_rrf     RRF over all lexical fields (surface + normalised) Cormack et al. 2009
rm3             RM3 on each field, then RRF                        Abdul-Jaleel et al. 2004
dense           bi-encoder retrieval                               Wang et al. 2024 (mE5)
dense_rocchio   dense PRF: Rocchio on top-k dense passages         Li et al. 2022
hybrid_rrf      RRF(lexical, dense)                                Cormack et al. 2009
ce_rerank       cross-encoder reranking of a base ranking          Nogueira & Cho 2019
query2doc       query x5 + LLM pseudo-document, BM25               Wang et al. 2023
hyde            mean embedding of query + LLM pseudo-documents     Gao et al. 2023
llm_feedback    query + LLM texts written from retrieved documents  Lei et al. 2024 (CSQE),
                (texts generated elsewhere, read from a file)      Jagerman et al. 2023 (PRF)
dgqe            the proposed method (configurable; ablations and the
                "dense PRF for BM25" baseline of Jedidi & Lin 2026 are DGQE configs)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from dgqe.context import SearchContext
from dgqe.feedback.rm3 import rm3_query
from dgqe.feedback.rocchio import rocchio_vector
from dgqe.generation.base import PROMPTS
from dgqe.method.pipeline import DGQE, DGQEConfig
from dgqe.retrieval.base import Ranking, ranked_ids
from dgqe.retrieval.fusion import rrf
from dgqe.retrieval.rerank import apply_rerank

System = Callable[[str], tuple[Ranking, dict]]


def _fuse_fields(ctx: SearchContext, runs: list[Ranking]) -> Ranking:
    return runs[0] if len(runs) == 1 else rrf(runs, k=ctx.rrf_k, depth=ctx.depth)


def _maybe_hybrid(ctx: SearchContext, qid: str, ranking: Ranking, hybrid: bool) -> Ranking:
    return rrf([ranking, ctx.dense_ranking(qid)], k=ctx.rrf_k, depth=ctx.depth) if hybrid else ranking


def _pseudo_docs(ctx: SearchContext, qid: str, n: int) -> list[str]:
    """LLM pseudo-documents for a query (cached; shared by HyDE and query2doc)."""
    def gen():
        if ctx.generator is None:
            raise RuntimeError("this system needs ctx.generator (see --with-llm)")
        prompt = PROMPTS.get(ctx.dataset.language, PROMPTS["en"])["passage"]
        return ctx.generator.generate([prompt.format(q=ctx.dataset.queries[qid])] * n)
    return ctx._memo(("pseudo", qid, n), gen)


def _read_llm_outputs(path: str) -> dict[tuple[str, str], list[str]]:
    import json

    out = {}
    with open(path, encoding="utf-8") as fh:
        for r in map(json.loads, filter(str.strip, fh)):
            out[(r["qid"], r["method"])] = [t.strip() for t in r["outputs"]]
    return out


def build_system(spec: dict, ctx: SearchContext) -> System:
    p = dict(spec)
    kind = p.pop("type")
    p.pop("name", None)
    hybrid = p.pop("hybrid", False)

    if kind == "bm25":
        idx = ctx.field_index(p.get("field", "surface"))
        return lambda q: (_maybe_hybrid(ctx, q, ctx.field_ranking(q, idx), hybrid), {})

    if kind == "lexical_rrf":
        if "fields" in p:                       # RRF over a chosen subset of fields
            ids = [ctx.field_index(n) for n in p["fields"]]
            return lambda q: (_maybe_hybrid(ctx, q, _fuse_fields(
                ctx, [ctx.field_ranking(q, i) for i in ids]), hybrid), {})
        return lambda q: (_maybe_hybrid(ctx, q, ctx.lexical_ranking(q), hybrid), {})

    if kind == "rm3":
        def rm3(q):
            runs = []
            for i in ctx.fused:
                f = ctx.fields[i]
                qt = f.query_terms(ctx.dataset.queries[q])
                q_new = rm3_query(f, qt, ctx.field_ranking(q, i), p.get("fb_docs", 10),
                                  p.get("fb_terms", 10), p.get("orig_weight", 0.5))
                runs.append(f.search_terms(q_new, ctx.depth))
            return _maybe_hybrid(ctx, q, _fuse_fields(ctx, runs), hybrid), {}
        return rm3

    if kind == "dense":
        return lambda q: (ctx.dense_ranking(q), {})

    if kind == "dense_rocchio":
        def dense_rocchio(q):
            fb = ranked_ids(ctx.dense_ranking(q), p.get("fb_docs", 3))
            v = rocchio_vector(ctx.query_vector(q), ctx.doc_vectors(fb),
                               alpha=1.0, beta=p.get("beta", 0.5))
            return ctx.dense.search_vector(v, ctx.depth), {}
        return dense_rocchio

    if kind == "hybrid_rrf":
        return lambda q: (ctx.hybrid_ranking(q), {})

    if kind == "ce_rerank":
        base = p.get("base", "hybrid")
        depth = p.get("depth", 100)
        getter = {"hybrid": ctx.hybrid_ranking, "lexical": ctx.lexical_ranking,
                  "dense": ctx.dense_ranking}[base]

        def ce(q):
            r = getter(q)
            head = ranked_ids(r, depth)
            logits = ctx.ce_logits(q, head)                      # cached across systems
            return apply_rerank(r, head, logits), {"ce_pairs": len(head)}
        return ce

    if kind == "query2doc":
        repeat, n = p.get("repeat", 5), p.get("n_docs", 1)

        def q2d(q):
            text = " ".join([ctx.dataset.queries[q]] * repeat + _pseudo_docs(ctx, q, n))
            runs = [ctx.fields[i].search(text, ctx.depth) for i in ctx.fused]
            return _maybe_hybrid(ctx, q, _fuse_fields(ctx, runs), hybrid), {}
        return q2d

    if kind == "hyde":
        n = p.get("n_docs", 1)

        def hyde(q):
            docs = ctx.dense.encode_docs(_pseudo_docs(ctx, q, n))
            v = np.vstack([ctx.query_vector(q)[None, :], docs]).mean(axis=0)
            v /= np.linalg.norm(v) or 1.0
            return ctx.dense.search_vector(v, ctx.depth), {}
        return hyde

    if kind == "llm_feedback":
        from dgqe.generation.feedback_prompts import cot_clean, csqe_sentences

        clean = {"csqe": csqe_sentences, "cot": cot_clean}
        texts = ctx._memo(("llm_feedback", p["file"]), lambda: _read_llm_outputs(p["file"]))
        parts, repeat, lower = p["parts"], p.get("repeat", 1), p.get("lowercase", False)

        def llm_feedback(q):
            exp = []
            for part in parts:                        # e.g. "keqe", "csqe_bm25:csqe", "cot_prf:cot"
                method, _, how = part.partition(":")
                outs = texts[(q, method)]
                exp += [clean[how](t) if how else t for t in outs]
            text = "\n".join([ctx.dataset.queries[q]] * repeat + exp)
            text = text.lower() if lower else text
            runs = [ctx.fields[i].search(text, ctx.depth) for i in ctx.fused]
            return _maybe_hybrid(ctx, q, _fuse_fields(ctx, runs), hybrid), {}
        return llm_feedback

    if kind == "dgqe":
        cfg = DGQEConfig.from_dict(p)
        return DGQE(ctx, cfg).run_query

    raise ValueError(f"unknown system type {kind!r}")


def needs(spec: dict) -> set[str]:
    """Which heavy resources a system needs: dense / cross_encoder / generator."""
    kind = spec["type"]
    req = set()
    if kind in {"dense", "dense_rocchio", "hybrid_rrf", "hyde", "dgqe"} or spec.get("hybrid"):
        req.add("dense")
    if kind == "ce_rerank":
        req |= {"dense", "cross_encoder"} if spec.get("base", "hybrid") != "lexical" else {"cross_encoder"}
    if kind == "dgqe" and spec.get("evidence", {}).get("judge", "cross_encoder") != "none":
        req.add("cross_encoder")
    if kind in {"query2doc", "hyde"}:
        req.add("generator")
    return req
