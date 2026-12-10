"""Toy corpus + lightweight fakes so tests need no model downloads."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from dgqe.context import SearchContext
from dgqe.data.loaders import Dataset
from dgqe.retrieval.base import top_k_indices
from dgqe.retrieval.bm25 import BM25Index
from dgqe.text.normalizers import build_analyzer
from dgqe.text.tokenize import tokenize

DOCS = {
    "d1": "Vitamin D deficiency is associated with bone fractures in elderly patients.",
    "d2": "Calcitriol, the active form of cholecalciferol, regulates calcium absorption.",
    "d3": "Bone mineral density decreases with age and low calcium intake.",
    "d4": "Deep learning models improve protein structure prediction.",
    "d5": "Protein folding is predicted by neural networks such as AlphaFold.",
    "d6": "Elderly patients with osteoporosis suffer hip fractures.",
    "d7": "Cholecalciferol supplementation and calcium absorption in older adults.",
    "d8": "Weather forecasting uses numerical simulation of the atmosphere.",
}
QUERIES = {"q1": "vitamin D and bone health", "q2": "neural protein structure prediction"}
QRELS = {"q1": {"d1": 1, "d7": 1, "d2": 1}, "q2": {"d4": 1, "d5": 1}}


class FakeDense:
    """Hashing-trick bag-of-words embeddings (deterministic)."""

    def __init__(self, ids, texts, dim=64):
        self.dim = dim
        self.doc_ids = list(ids)
        self.doc_emb = self.encode_docs(texts)

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok[:4].encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    encode_docs = encode_queries

    def search_vector(self, qvec, k):
        s = self.doc_emb @ qvec
        return {self.doc_ids[i]: float(s[i]) for i in top_k_indices(s, k)}


class FakeCrossEncoder:
    """logit = 2 * (#query tokens in passage) - 3."""

    def __init__(self):
        self.pairs_scored = 0

    def logits(self, query, passages):
        q = set(tokenize(query))
        self.pairs_scored += len(passages)
        return np.array([2.0 * len(q & set(tokenize(p))) - 3.0 for p in passages], dtype=np.float32)


class FakeGenerator:
    name = "fake"

    def generate(self, prompts, max_new_tokens=128):
        return ["cholecalciferol calcium bone density protein folding"] * len(prompts)


@pytest.fixture
def dataset():
    return Dataset(name="toy", doc_ids=list(DOCS), doc_texts=list(DOCS.values()),
                   queries=dict(QUERIES), qrels=dict(QRELS))


@pytest.fixture
def ctx(dataset):
    fields = [BM25Index(build_analyzer(kind, **kw)).build(dataset.doc_ids, dataset.doc_texts)
              for kind, kw in (("surface", {}), ("prefix", {"n": 5}))]
    c = SearchContext(dataset=dataset, fields=fields, depth=8)
    c.dense = FakeDense(dataset.doc_ids, dataset.doc_texts)
    c.cross_encoder = FakeCrossEncoder()
    c.generator = FakeGenerator()
    return c
