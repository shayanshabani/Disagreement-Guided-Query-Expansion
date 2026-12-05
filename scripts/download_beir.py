"""Download a BEIR dataset into data/<name>/ (corpus.jsonl, queries.jsonl, qrels/).

    python scripts/download_beir.py scifact

Tries the official UKP zip first; if that host is unreachable (it often is),
falls back to the Hugging Face mirror (BeIR/<name>, BeIR/<name>-qrels), whose
Parquet files are converted to the same JSONL layout.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

UKP_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
HF_API = "https://huggingface.co/api/datasets/BeIR/{repo}/tree/main/{folder}"
HF_FILE = "https://huggingface.co/datasets/BeIR/{repo}/resolve/main/{path}"
SPLITS = ("train", "dev", "test")


def from_ukp(name: str, out: Path) -> None:
    zip_path = out / f"{name}.zip"
    urllib.request.urlretrieve(UKP_URL.format(name=name), zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():                      # refuse path traversal
            if Path(member).is_absolute() or ".." in Path(member).parts:
                raise RuntimeError(f"unsafe path in archive: {member}")
        zf.extractall(out)
    zip_path.unlink()
    shutil.rmtree(out / "__MACOSX", ignore_errors=True)


def _parquet_to_jsonl(repo: str, folder: str, target: Path) -> None:
    import pyarrow.parquet as pq

    with urllib.request.urlopen(HF_API.format(repo=repo, folder=folder), timeout=30) as r:
        files = [f["path"] for f in json.load(r) if f["path"].endswith(".parquet")]
    with target.open("w", encoding="utf-8") as fh:
        for path in files:
            local = target.with_suffix(".parquet")
            urllib.request.urlretrieve(HF_FILE.format(repo=repo, path=path), local)
            for row in pq.read_table(local).to_pylist():
                fh.write(json.dumps({k: row.get(k, "") for k in ("_id", "title", "text")},
                                    ensure_ascii=False) + "\n")
            local.unlink()


def from_huggingface(name: str, target: Path) -> None:
    (target / "qrels").mkdir(parents=True, exist_ok=True)
    _parquet_to_jsonl(name, "corpus", target / "corpus.jsonl")
    _parquet_to_jsonl(name, "queries", target / "queries.jsonl")
    for split in SPLITS:
        try:
            urllib.request.urlretrieve(HF_FILE.format(repo=f"{name}-qrels", path=f"{split}.tsv"),
                                       target / "qrels" / f"{split}.tsv")
        except Exception:                                # not every dataset has every split
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="BEIR dataset name, e.g. scifact, nfcorpus, fiqa")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out)
    target = out / args.name
    if (target / "corpus.jsonl").exists():
        print(f"{target} already exists")
        return
    out.mkdir(parents=True, exist_ok=True)
    try:
        print("trying UKP mirror ...")
        from_ukp(args.name, out)
    except Exception as err:
        print(f"UKP failed ({err}); using Hugging Face mirror ...")
        from_huggingface(args.name, target)
    print(f"done -> {target}")


if __name__ == "__main__":
    main()
