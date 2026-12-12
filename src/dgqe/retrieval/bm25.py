"""BM25 over a sparse matrix, with *weighted* queries.

Weighted queries are what query expansion needs: the expanded query is a
term -> weight map, scored as  sum_t w_t * BM25(t, d)  (Robertson & Zaragoza
2009; Lucene-style IDF). Defaults k1=0.9, b=0.4 follow Anserini's BEIR setup.

The index also keeps raw term counts so that feedback models (RM3, the DGQE
term scorer) can read p(t|d) and p(t|C) without re-tokenising.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse

from dgqe.retrieval.base import Ranking, top_k_indices
from dgqe.text.normalizers import Analyzer


class BM25Index:
    def __init__(self, analyzer: Analyzer, k1: float = 0.9, b: float = 0.4):
        self.analyzer = analyzer
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.vocab: dict[str, int] = {}
        self.inv_vocab: list[str] = []
        self._doc_terms: dict[int, dict[str, float]] = {}

    @property
    def name(self) -> str:
        return f"bm25[{self.analyzer.name}]"

    # ------------------------------------------------------------------ build
    def build(self, doc_ids: list[str], doc_texts: list[str]) -> "BM25Index":
        self.doc_ids = list(doc_ids)
        self.doc_pos = {d: i for i, d in enumerate(self.doc_ids)}
        rows, cols, vals = [], [], []
        for i, text in enumerate(doc_texts):
            for term, c in Counter(self.analyzer.analyze(text)).items():
                j = self.vocab.setdefault(term, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.inv_vocab = [""] * len(self.vocab)
        for t, j in self.vocab.items():
            self.inv_vocab[j] = t

        n_docs, n_terms = len(doc_ids), len(self.vocab)
        tf = sparse.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)),
                               shape=(n_docs, n_terms))
        self.tf = tf                                         # raw counts (CSR)
        self.doc_len = np.asarray(tf.sum(axis=1)).ravel()
        self.avgdl = float(self.doc_len.mean()) if n_docs else 0.0
        self.df = np.bincount(tf.indices, minlength=n_terms).astype(np.float64)
        self.cf = np.asarray(tf.sum(axis=0)).ravel().astype(np.float64)
        self.total_terms = float(self.cf.sum())
        self.idf = np.log(1.0 + (n_docs - self.df + 0.5) / (self.df + 0.5))

        # Pre-compute the BM25 weight of every (doc, term) posting.
        w = tf.tocoo()
        norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[w.row] / max(self.avgdl, 1e-9))
        data = self.idf[w.col] * w.data * (self.k1 + 1.0) / (w.data + norm)
        self.weights = sparse.csc_matrix((data.astype(np.float32), (w.row, w.col)),
                                         shape=(n_docs, n_terms))
        return self

    # ---------------------------------------------------------------- queries
    def query_terms(self, text: str) -> dict[str, float]:
        """Analyse a query into a term -> count map."""
        return dict(Counter(self.analyzer.analyze(text)))

    def score(self, weighted_terms: dict[str, float]) -> np.ndarray:
        ids, ws = [], []
        for t, w in weighted_terms.items():
            j = self.vocab.get(t)
            if j is not None and w != 0:
                ids.append(j)
                ws.append(w)
        if not ids:
            return np.zeros(len(self.doc_ids), dtype=np.float32)
        return np.asarray(self.weights[:, ids] @ np.asarray(ws, dtype=np.float32)).ravel()

    def search_terms(self, weighted_terms: dict[str, float], k: int) -> Ranking:
        scores = self.score(weighted_terms)
        idx = top_k_indices(scores, k)
        return {self.doc_ids[i]: float(scores[i]) for i in idx if scores[i] > 0}

    def search(self, text: str, k: int) -> Ranking:
        return self.search_terms(self.query_terms(text), k)

    # ------------------------------------------------------ feedback helpers
    def doc_term_counts(self, doc_idx: int) -> dict[str, float]:
        counts = self._doc_terms.get(doc_idx)
        if counts is None:
            a, b = self.tf.indptr[doc_idx], self.tf.indptr[doc_idx + 1]
            counts = {self.inv_vocab[j]: float(c)
                      for j, c in zip(self.tf.indices[a:b], self.tf.data[a:b])}
            self._doc_terms[doc_idx] = counts              # shared: callers must not modify it
        return counts

    def collection_prob(self, term: str) -> float:
        j = self.vocab.get(term)
        return 0.0 if j is None else self.cf[j] / self.total_terms

    def term_idf(self, term: str) -> float:
        j = self.vocab.get(term)
        return 0.0 if j is None else float(self.idf[j])
