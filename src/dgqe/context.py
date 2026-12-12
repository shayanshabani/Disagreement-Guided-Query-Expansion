"""SearchContext: the resources every system needs, plus per-query caches.

First-stage rankings (each BM25 field, the lexical fusion, dense) and
cross-encoder scores are computed once per query and shared by all systems,
so comparisons are fair and experiments stay cheap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dgqe.data.loaders import Dataset
from dgqe.retrieval.base import Ranking
from dgqe.retrieval.bm25 import BM25Index
from dgqe.retrieval.fusion import rrf


@dataclass
class SearchContext:
    dataset: Dataset
    fields: list[BM25Index]                  # lexical views (surface, prefix5, lemma...)
    fuse_ids: list[int] | None = None        # fields fused into the lexical ranking (default: all)
    dense: object | None = None              # DenseRetriever
    cross_encoder: object | None = None      # CrossEncoderScorer
    generator: object | None = None          # Generator (HyDE / query2doc)
    depth: int = 1000
    rrf_k: int = 60
    ce_cache_path: Path | None = None        # cross-encoder logits kept on disk between runs
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._ce_saved = 0
        if self.ce_cache_path and Path(self.ce_cache_path).exists():
            stored = json.loads(Path(self.ce_cache_path).read_text(encoding="utf-8"))
            for qid, docs in stored.items():
                for d, s in docs.items():
                    self._cache[("ce", qid, d)] = s
                    self._ce_saved += 1

    # ----------------------------------------------------------- utilities
    def doc_text(self, doc_id: str) -> str:
        return self.dataset.doc_texts[self.dataset.doc_index(doc_id)]

    def field(self, name: str) -> BM25Index:
        for f in self.fields:
            if f.analyzer.normalizer.name == name or f.name == name:
                return f
        raise KeyError(f"no lexical field named {name!r}; have {[f.name for f in self.fields]}")

    @property
    def fused(self) -> list[int]:
        return list(range(len(self.fields))) if self.fuse_ids is None else self.fuse_ids

    def field_index(self, name: str) -> int:
        return self.fields.index(self.field(name))

    def _memo(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # ------------------------------------------------------ first stage
    def field_ranking(self, qid: str, field_idx: int) -> Ranking:
        f = self.fields[field_idx]
        return self._memo(("bm25", qid, field_idx),
                          lambda: f.search(self.dataset.queries[qid], self.depth))

    def lexical_ranking(self, qid: str) -> Ranking:
        """RRF over the fused lexical fields (just the field itself if only one)."""
        def build():
            runs = [self.field_ranking(qid, i) for i in self.fused]
            return runs[0] if len(runs) == 1 else rrf(runs, k=self.rrf_k, depth=self.depth)
        return self._memo(("lexical", qid), build)

    def query_vector(self, qid: str) -> np.ndarray:
        return self._memo(("qvec", qid),
                          lambda: self.dense.encode_queries([self.dataset.queries[qid]])[0])

    def dense_ranking(self, qid: str) -> Ranking:
        return self._memo(("dense", qid),
                          lambda: self.dense.search_vector(self.query_vector(qid), self.depth))

    def hybrid_ranking(self, qid: str) -> Ranking:
        return self._memo(("hybrid", qid), lambda: rrf(
            [self.lexical_ranking(qid), self.dense_ranking(qid)], k=self.rrf_k, depth=self.depth))

    # ------------------------------------------------------ cross-encoder
    def ce_logits(self, qid: str, doc_ids: list[str]) -> np.ndarray:
        """Cross-encoder logits with a per-(query, doc) cache."""
        missing = [d for d in doc_ids if ("ce", qid, d) not in self._cache]
        if missing:
            scores = self.cross_encoder.logits(self.dataset.queries[qid],
                                               [self.doc_text(d) for d in missing])
            for d, s in zip(missing, scores):
                self._cache[("ce", qid, d)] = float(s)
        return np.array([self._cache[("ce", qid, d)] for d in doc_ids], dtype=np.float32)

    def save_ce_cache(self) -> None:
        """Write the cross-encoder logits to ce_cache_path (if set and changed)."""
        if not self.ce_cache_path:
            return
        out: dict[str, dict[str, float]] = {}
        n = 0
        for key, s in self._cache.items():
            if key[0] == "ce":
                out.setdefault(key[1], {})[key[2]] = s
                n += 1
        if n == self._ce_saved:
            return
        path = Path(self.ce_cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")                       # never leave a half-written cache
        tmp.write_text(json.dumps(out), encoding="utf-8")
        tmp.replace(path)
        self._ce_saved = n

    def doc_vectors(self, doc_ids: list[str]) -> np.ndarray:
        idx = [self.dataset.doc_index(d) for d in doc_ids]
        return self.dense.doc_emb[idx]
