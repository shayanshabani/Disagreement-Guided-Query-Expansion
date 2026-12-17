"""GPU part of the FiQA experiment: embeddings, judge scores and LLM pseudo-documents.

Needs only inputs/ next to this file; writes outputs/ and dgqe_fiqa_outputs.zip.
Started by run.sh. Finished parts are skipped, so it can be restarted at any time.
"""

import json
import os
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / "models"))          # models stay in this folder
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

IN, OUT = HERE / "inputs", HERE / "outputs"
SETS = ["fiqa_tr", "fiqa_en"]
E5 = "intfloat/multilingual-e5-base"
JUDGES = {"mmini": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", 384), "bge": ("BAAI/bge-reranker-v2-m3", 512)}
DEVICE = os.environ.get("DGQE_DEVICE", "cuda")
BATCH = int(os.environ.get("BATCH", "128"))
# pseudo-documents for HyDE and query2doc, as for NFCorpus (step 4): 8 samples, T=0.7, 128 tokens
LLM = os.environ.get("LLM", "Qwen/Qwen2.5-7B-Instruct")
N_SAMPLES, TEMPERATURE, MAX_NEW_TOKENS, SEED = 8, 0.7, 128, 13
GEN_BATCH = int(os.environ.get("GEN_BATCH", "8"))      # prompts per step (x 8 samples)
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_done(path, write):
    """Write to a temporary name first, so a file that exists is always complete."""
    tmp = path.with_name("tmp_" + path.name)
    write(tmp)
    tmp.replace(path)


def embed(model, texts, prefix, bar=False):
    e = model.encode([prefix + t for t in texts], batch_size=BATCH, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=bar)
    return e.astype(np.float16)


def top(scores, k):
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.lexsort((idx, -scores[idx]))]


def main():
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch does not see the GPU. See 'If something goes wrong' in README.txt")
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
    print("GPU:", gpu, "| torch", torch.__version__, "| batch", BATCH, flush=True)
    OUT.mkdir(exist_ok=True)
    meta_path = OUT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"gpu": gpu, "torch": torch.__version__}

    def log(key, n, t0):
        meta[key] = {"n": n, "seconds": round(time.time() - t0, 1)}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"   {key}: {n} in {(time.time() - t0) / 60:.1f} min", flush=True)

    # 1. document and query embeddings
    if not all((OUT / f"emb_{s}.npz").exists() for s in SETS):
        model = SentenceTransformer(E5, device=DEVICE)
        model.max_seq_length = 256
        check = read_jsonl(IN / "check_e5.jsonl")
        got = embed(model, [c["text"] for c in check], "passage: ").astype(np.float32)
        cos = (got * np.array([c["emb"] for c in check], dtype=np.float32)).sum(1).min()
        print(f"1. embeddings (check: lowest similarity to known vectors {cos:.4f})", flush=True)
        if cos < 0.999:
            raise SystemExit("CHECK FAILED (embeddings): please send this output")
        for s in SETS:
            if (OUT / f"emb_{s}.npz").exists():
                continue
            t0 = time.time()
            docs, queries = read_jsonl(IN / f"docs_{s}.jsonl"), read_jsonl(IN / f"queries_{s}.jsonl")
            d = embed(model, [r["text"] for r in docs], "passage: ", bar=True)
            q = embed(model, [r["text"] for r in queries], "query: ")
            write_done(OUT / f"emb_{s}.npz", lambda p: np.savez(p, docs=d, queries=q))
            log(f"embed|{s}", len(docs), t0)
        del model
        torch.cuda.empty_cache()

    # 2. pairs: dense top-20 and the top-100 of RRF(BM25, dense)
    pairs = {}
    for s in SETS:
        docs, queries = read_jsonl(IN / f"docs_{s}.jsonl"), read_jsonl(IN / f"queries_{s}.jsonl")
        bm25 = {r["qid"]: r["docs"] for r in read_jsonl(IN / f"bm25_{s}.jsonl")}
        e = np.load(OUT / f"emb_{s}.npz")
        D, Q = e["docs"].astype(np.float32), e["queries"].astype(np.float32)
        assert D.shape == (len(docs), 768) and np.isfinite(D).all() and np.isfinite(Q).all()
        pairs[s] = []
        for r, v in zip(queries, Q):
            dense = [docs[i]["doc_id"] for i in top(D @ v, 1000)]
            rrf = {}
            for ranking in (bm25[r["qid"]], dense):
                for rank, doc in enumerate(ranking, 1):
                    rrf[doc] = rrf.get(doc, 0.0) + 1.0 / (60 + rank)
            head = sorted(rrf, key=lambda x: (-rrf[x], x))[:105]
            pairs[s] += [(r["qid"], doc) for doc in sorted(set(head) | set(dense[:20]))]
        print(f"2. {s}: {len(pairs[s])} pairs to score per judge", flush=True)

    # 3. judge scores
    for judge, (name, max_len) in JUDGES.items():
        todo = [s for s in SETS if not (OUT / f"scores_{s}_{judge}.jsonl").exists()]
        if not todo:
            continue
        model = CrossEncoder(name, max_length=max_len, device=DEVICE, model_kwargs={"torch_dtype": DTYPE})

        def score(rows):
            x = np.asarray(model.predict(rows, batch_size=BATCH, activation_fn=torch.nn.Identity(),
                                         show_progress_bar=len(rows) > 1000), dtype=np.float32)
            return x[:, -1] if x.ndim == 2 else x

        check = read_jsonl(IN / f"check_{judge}.jsonl")
        diff = np.abs(score([(c["query"], c["text"]) for c in check]) - np.array([c["score"] for c in check])).max()
        print(f"3. judge {judge} (check: largest difference to known scores {diff:.3f})", flush=True)
        if diff > 0.5:
            raise SystemExit(f"CHECK FAILED ({judge}): please send this output")
        for s in todo:
            t0 = time.time()
            q = {r["qid"]: r["text"] for r in read_jsonl(IN / f"queries_{s}.jsonl")}
            d = {r["doc_id"]: r["text"] for r in read_jsonl(IN / f"docs_{s}.jsonl")}
            values = score([(q[a], d[b]) for a, b in pairs[s]])
            assert np.isfinite(values).all(), f"invalid scores ({judge}, {s})"
            text = "".join(json.dumps({"qid": a, "doc_id": b, "score": round(float(v), 5)}) + "\n"
                           for (a, b), v in zip(pairs[s], values))
            write_done(OUT / f"scores_{s}_{judge}.jsonl", lambda p: p.write_text(text, encoding="utf-8"))
            log(f"judge|{judge}|{s}", len(values), t0)
        del model
        torch.cuda.empty_cache()

    # 4. pseudo-documents
    todo_sets = [s for s in SETS if not (OUT / f"pseudo_docs_{s}.jsonl").exists()]
    if todo_sets:
        tok = AutoTokenizer.from_pretrained(LLM)
        tok.padding_side = "left"
        bf16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16 else torch.float16 if DEVICE == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=dtype).to(DEVICE).eval()
        print(f"4. pseudo-documents with {LLM} ({dtype})", flush=True)
        for s in todo_sets:
            t0 = time.time()
            part = OUT / f"part_pseudo_docs_{s}.jsonl"       # chunks, so a restart continues
            done = []
            if part.exists():
                for line in part.read_text(encoding="utf-8").splitlines():
                    try:
                        done.append(json.loads(line))
                    except json.JSONDecodeError:              # half-written last line
                        pass
                part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
            prompts = read_jsonl(IN / f"prompts_{s}.jsonl")
            todo = prompts[len(done):]
            for i in range(0, len(todo), GEN_BATCH):
                rows = todo[i:i + GEN_BATCH]
                torch.manual_seed(SEED + len(done) + i)
                chats = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                                 add_generation_prompt=True) for r in rows]
                enc = tok(chats, return_tensors="pt", padding=True).to(DEVICE)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                                         temperature=TEMPERATURE, num_return_sequences=N_SAMPLES,
                                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
                texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                with part.open("a", encoding="utf-8") as fh:
                    for j, r in enumerate(rows):
                        outs = [t.strip() for t in texts[j * N_SAMPLES:(j + 1) * N_SAMPLES]]
                        fh.write(json.dumps({**r, "model": LLM, "outputs": outs}, ensure_ascii=False) + "\n")
                n, secs = i + len(rows), time.time() - t0
                if (i // GEN_BATCH) % 10 == 0 or n == len(todo):
                    print(f"   {s}: {len(done) + n}/{len(prompts)} prompts, about "
                          f"{secs / n * (len(todo) - n) / 60:.0f} min left", flush=True)
            rows = read_jsonl(part)
            empty = sum(not t for r in rows for t in r["outputs"])
            assert len(rows) == len(prompts) and empty < len(rows), f"pseudo-documents incomplete ({s})"
            part.replace(OUT / f"pseudo_docs_{s}.jsonl")
            log(f"generate|{s}", len(rows), t0)
            meta[f"generate|{s}"].update(model=LLM, dtype=str(dtype), n=N_SAMPLES, temperature=TEMPERATURE,
                                         max_new_tokens=MAX_NEW_TOKENS, empty_outputs=empty)
            meta_path.write_text(json.dumps(meta, indent=1))
        del model
        torch.cuda.empty_cache()

    zip_path = HERE / "dgqe_fiqa_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if not f.name.startswith("tmp_"):
                z.write(f, f"fiqa/{f.name}")
    print(f"\nALL DONE. Please send back: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
