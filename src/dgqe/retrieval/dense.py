"""Dense bi-encoder retrieval with exact (brute-force) inner-product search.

Corpus embeddings are cached on disk because encoding is the expensive step.
Exact search is fine for corpora up to ~10^6 passages on a laptop; swap in
FAISS here if a collection gets larger.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from dgqe.retrieval.base import Ranking, top_k_indices


def pick_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def embedding_cache_file(cache_dir: str | Path, model_name: str, doc_prefix: str, cache_key: str,
                         doc_ids: list[str], doc_texts: list[str]) -> Path:
    digest = hashlib.md5("|".join([model_name, doc_prefix, cache_key, str(len(doc_ids)),
                                   doc_ids[0], doc_ids[-1], doc_texts[0][:300], doc_texts[-1][:300]])
                         .encode()).hexdigest()[:12]
    return Path(cache_dir) / f"emb_{cache_key}_{digest}.npy"


class DenseRetriever:
    def __init__(self, model_name: str, query_prefix: str = "", doc_prefix: str = "",
                 batch_size: int = 64, max_seq_length: int = 256,
                 device: str | None = None, cache_dir: str | Path | None = "cache"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.model = SentenceTransformer(model_name, device=pick_device(device))
        self.model.max_seq_length = max_seq_length
        self.doc_ids: list[str] = []
        self.doc_emb: np.ndarray | None = None

    @property
    def name(self) -> str:
        return f"dense[{self.model_name.split('/')[-1]}]"

    def _encode(self, texts: list[str], prefix: str, progress: bool = False) -> np.ndarray:
        emb = self.model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=progress)
        return emb.astype(np.float32)

    def index(self, doc_ids: list[str], doc_texts: list[str], cache_key: str = "") -> "DenseRetriever":
        self.doc_ids = list(doc_ids)
        path = None
        if self.cache_dir is not None:
            path = embedding_cache_file(self.cache_dir, self.model_name, self.doc_prefix,
                                        cache_key, doc_ids, doc_texts)
            if path.exists():
                self.doc_emb = np.load(path)
                return self
        self.doc_emb = self._encode(doc_texts, self.doc_prefix, progress=True)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.doc_emb)
        return self

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.query_prefix)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.doc_prefix)

    def search_vector(self, qvec: np.ndarray, k: int) -> Ranking:
        scores = self.doc_emb @ qvec
        idx = top_k_indices(scores, k)
        return {self.doc_ids[i]: float(scores[i]) for i in idx}

    def search(self, text: str, k: int) -> Ranking:
        return self.search_vector(self.encode_queries([text])[0], k)
