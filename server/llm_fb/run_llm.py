"""Generates the texts of the CSQE and LLM-PRF baselines with Qwen2.5-7B-Instruct.

Needs only inputs/ next to this file; writes outputs/ and dgqe_llm_outputs.zip.
Started by run.sh. Finished work is kept, so it can be restarted at any time.
"""

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_shared = HERE.parent / "dgqe_fiqa" / "models"                   # models of the first job, if still there
os.environ.setdefault("HF_HOME", str(_shared if _shared.is_dir() else HERE / "models"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

import torch  # noqa: E402

IN, OUT = HERE / "inputs", HERE / "outputs"
SETS = ["nfcorpus_tr", "nfcorpus_en", "fiqa_tr", "fiqa_en"]
LLM_NAME = os.environ.get("LLM", "Qwen/Qwen2.5-7B-Instruct")
BACKEND = os.environ.get("BACKEND", "auto")                # auto | vllm | hf
CHUNK = int(os.environ.get("CHUNK", "500"))                # requests saved together
GPU_UTIL = float(os.environ.get("GPU_UTIL", "0.85"))
HF_BATCH = int(os.environ.get("HF_BATCH", "4"))
DEVICE = os.environ.get("DGQE_DEVICE", "cuda")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        rows = []
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:                   # half-written last line after a crash
                pass
        return rows


def seed_of(r):
    return int(hashlib.md5(f"{r['qid']}|{r['method']}".encode()).hexdigest()[:8], 16)


class VLLM:
    def __init__(self):
        from vllm import LLM, SamplingParams
        self.SP = SamplingParams
        dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        self.llm = LLM(LLM_NAME, dtype=dtype, max_model_len=8192, gpu_memory_utilization=GPU_UTIL, seed=13)
        self.info = {"backend": "vllm", "dtype": dtype, "vllm": __import__("vllm").__version__}

    def run(self, rows):
        params = [self.SP(n=r["n"], temperature=r["temperature"], max_tokens=r["max_tokens"], seed=seed_of(r))
                  for r in rows]
        res = self.llm.chat([r["messages"] for r in rows], sampling_params=params, use_tqdm=False)
        return [[o.text for o in x.outputs] for x in res]


class HF:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(LLM_NAME)
        self.tok.padding_side = "left"
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if DEVICE == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=dtype).to(DEVICE).eval()
        self.info = {"backend": "hf", "dtype": str(dtype)}

    def run(self, rows):
        key = lambda r: (r["n"], r["temperature"], r["max_tokens"])  # noqa: E731
        groups, out = [], []
        for r in rows:                                     # batches of requests with the same settings
            if groups and len(groups[-1]) < HF_BATCH and key(groups[-1][0]) == key(r):
                groups[-1].append(r)
            else:
                groups.append([r])
        for group in groups:
            r0 = group[0]
            torch.manual_seed(seed_of(r0))
            chats = [self.tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                     for r in group]
            enc = self.tok(chats, return_tensors="pt", padding=True).to(DEVICE)
            sample = r0["temperature"] > 0
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=r0["max_tokens"], do_sample=sample,
                                          temperature=r0["temperature"] if sample else None, top_p=1.0 if sample else None,
                                          top_k=0 if sample else None, num_return_sequences=r0["n"],
                                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out += [texts[j * r0["n"]:(j + 1) * r0["n"]] for j in range(len(group))]
        return out


def main():
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch does not see the GPU. See 'If something goes wrong' in README.txt")
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
    print("GPU:", gpu, "| torch", torch.__version__, "| models in", os.environ["HF_HOME"], flush=True)
    OUT.mkdir(exist_ok=True)
    meta_path = OUT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"gpu": gpu, "model": LLM_NAME}
    engine = None
    for s in SETS:
        final = OUT / f"outputs_{s}.jsonl"
        if final.exists():
            continue
        part = OUT / f"part_outputs_{s}.jsonl"
        done = read_jsonl(part) if part.exists() else []
        if part.exists():                                  # rewrite without a broken last line
            part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
        have = {(r["qid"], r["method"]) for r in done}
        reqs = read_jsonl(IN / f"requests_{s}.jsonl")
        todo = [r for r in reqs if (r["qid"], r["method"]) not in have]
        todo.sort(key=lambda r: (r["n"], r["temperature"], r["max_tokens"], r["method"]))   # same settings together
        if todo and engine is None:
            if BACKEND in ("auto", "vllm"):
                try:
                    engine = VLLM()
                except Exception as e:                     # noqa: BLE001
                    if BACKEND == "vllm":
                        raise
                    print(f"vLLM could not start ({type(e).__name__}: {str(e)[:300]})\n"
                          "-> continuing with plain Transformers (slower, same results format)", flush=True)
            if engine is None:
                engine = HF()
            meta.update(engine.info)
            print("backend:", engine.info, flush=True)
        t0, n0 = time.time(), len(todo)
        print(f"{s}: {len(reqs) - len(todo)}/{len(reqs)} requests already done", flush=True)
        for i in range(0, len(todo), CHUNK):
            rows = todo[i:i + CHUNK]
            texts = engine.run(rows)
            with part.open("a", encoding="utf-8") as fh:
                for r, outs in zip(rows, texts):
                    fh.write(json.dumps({"qid": r["qid"], "method": r["method"], "outputs": [t.strip() for t in outs]},
                                        ensure_ascii=False) + "\n")
            n = i + len(rows)
            left = (time.time() - t0) / n * (n0 - n) / 60
            print(f"   {s}: {len(reqs) - n0 + n}/{len(reqs)} requests, about {left:.0f} min left for this set", flush=True)
        rows = read_jsonl(part)
        empty = sum(not t for r in rows for t in r["outputs"])
        total = sum(len(r["outputs"]) for r in rows)
        assert len({(r["qid"], r["method"]) for r in rows}) == len(reqs), f"requests missing ({s})"
        if empty > 0.2 * total:
            raise SystemExit(f"CHECK FAILED: {empty} of {total} outputs are empty ({s}); please send nohup.txt")
        part.replace(final)
        meta[s] = {"requests": len(reqs), "generations": total, "empty": empty, "seconds": round(time.time() - t0, 1)}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"   {s} done in {(time.time() - t0) / 60:.1f} min ({empty} empty outputs)", flush=True)
    zip_path = HERE / "dgqe_llm_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if not f.name.startswith("part_"):
                z.write(f, f"llm_fb/{f.name}")
    print(f"\nALL DONE. Please send back: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
