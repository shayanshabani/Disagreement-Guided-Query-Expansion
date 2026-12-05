"""Dataset loading in the BEIR on-disk format.

Every collection we use (SciFact, the Turkish BEIR translations used by
TurkColBERT, and RAGTurk after conversion) is stored as::

    <root>/corpus.jsonl        {"_id": ..., "title": ..., "text": ...}
    <root>/queries.jsonl       {"_id": ..., "text": ...}
    <root>/qrels/<split>.tsv   query-id <tab> corpus-id <tab> score   (header row)

Keeping one format means a new collection only needs a converter script.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

Qrels = dict[str, dict[str, int]]


@dataclass
class Dataset:
    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: Qrels
    language: str = "en"
    _doc_index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._doc_index = {d: i for i, d in enumerate(self.doc_ids)}

    def doc_index(self, doc_id: str) -> int:
        return self._doc_index[doc_id]

    @property
    def num_docs(self) -> int:
        return len(self.doc_ids)

    def subset_queries(self, max_queries: int | None, seed: int = 13) -> "Dataset":
        """Return a copy restricted to (a random sample of) judged queries."""
        qids = sorted(q for q in self.queries if q in self.qrels)
        if max_queries is not None and max_queries < len(qids):
            rng = random.Random(seed)
            qids = sorted(rng.sample(qids, max_queries))
        return Dataset(
            name=self.name,
            doc_ids=self.doc_ids,
            doc_texts=self.doc_texts,
            queries={q: self.queries[q] for q in qids},
            qrels={q: self.qrels[q] for q in qids},
            language=self.language,
        )


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_qrels(path: Path) -> Qrels:
    qrels: Qrels = {}
    with path.open(encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if not row or row[0] in ("query-id", "qid"):
                continue
            qid, did, rel = row[0], row[1], int(float(row[2]))
            if rel > 0:
                qrels.setdefault(qid, {})[did] = rel
    return qrels


def load_beir_dataset(root: str | Path, split: str = "test", language: str = "en",
                      name: str | None = None, use_title: bool = True) -> Dataset:
    """use_title=False drops titles (e.g. SciFact-TR keeps untranslated English titles)."""
    root = Path(root)
    doc_ids, doc_texts = [], []
    for rec in _read_jsonl(root / "corpus.jsonl"):
        title = (rec.get("title") or "").strip()
        text = (rec.get("text") or "").strip()
        doc_ids.append(str(rec["_id"]))
        doc_texts.append(f"{title}. {text}" if title and use_title else text)
    queries = {str(r["_id"]): r["text"] for r in _read_jsonl(root / "queries.jsonl")}
    qrels = load_qrels(root / "qrels" / f"{split}.tsv")
    queries = {q: t for q, t in queries.items() if q in qrels}
    return Dataset(name=name or root.name, doc_ids=doc_ids, doc_texts=doc_texts,
                   queries=queries, qrels=qrels, language=language)
