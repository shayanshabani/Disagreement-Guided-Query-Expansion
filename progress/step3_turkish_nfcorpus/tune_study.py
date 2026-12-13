"""Tune study of step 3: lexical setups x expansion methods on NFCorpus-TR tune.

    PYTHONPATH=src python progress/step3_turkish_nfcorpus/tune_study.py configs/nfcorpus_tr_tune.yaml

One context is built (all five fields); the script switches which fields are fused,
so the dense run and the cross-encoder scores are shared by all setups (~33 min CPU).
"""
import sys
import time

from dgqe.baselines.registry import build_system
from dgqe.evaluation.metrics import evaluate, mean
from dgqe.evaluation.robustness import win_tie_loss
from dgqe.evaluation.significance import paired_randomization_test as prt
from dgqe.experiment import build_context, load_config

M = ["ndcg@10", "recall@100", "map"]


class E:
    def __init__(s, cfgp):
        s.cfg = load_config(cfgp)
        s.ctx = build_context(s.cfg, {"dense", "cross_encoder"})
        s.pq, s.d = {}, {}

    def run(s, name, spec, ref=None):
        f = build_system({"name": name, **spec}, s.ctx)
        run = {}
        s.d[name] = {}
        for q in s.ctx.dataset.queries:
            run[q], s.d[name][q] = f(q)
        e = evaluate(run, s.ctx.dataset.qrels, M)
        s.pq[name] = e
        line = f"{name:28s} " + " ".join(f"{mean(e[m]):.4f}" for m in M)
        if ref:
            r = s.pq[ref]
            line += f"  vs {ref}: " + " ".join(f"{mean(e[m]) - mean(r[m]):+.4f}(p={prt(e[m], r[m], 2000):.3f})" for m in M)
            line += " W/T/L %d/%d/%d" % win_tie_loss(e["ndcg@10"], r["ndcg@10"])
        print(line, flush=True)


t=time.time()
e=E(sys.argv[1]); ctx=e.ctx; print("queries",len(ctx.dataset.queries),"fields",[f.name for f in ctx.fields],round(time.time()-t),"s",flush=True)
def s(ev=None,k=10,**pool):
    return {"type":"dgqe","pool":{"max_size":k,"source":"dense_topk",**pool},"evidence":ev or {"mode":"soft","temperature":3.0},"terms":{"lam":0.0},"selection":{"n_terms":20,"mu":0.7},"alpha":0.5,"output":"lexical"}
def setup(names):
    ctx.fuse_ids=[ctx.field_index(n) for n in names]
    for k in [k for k in ctx._cache if k[0] in ("lexical","hybrid")]: del ctx._cache[k]
e.run("dense",{"type":"dense"})
SETUPS=[["surface"],["prefix5"],["snowball_turkish"],["zeyrek_stem"],["zeyrek_root"],["surface","zeyrek_stem"],["prefix5","zeyrek_root"]]
for names in SETUPS:
    tag="+".join(names); setup(names); print("##",tag,flush=True)
    e.run(f"{tag}|bm25",{"type":"lexical_rrf"}); e.run(f"{tag}|hybrid",{"type":"hybrid_rrf"})
    best=None
    for fd,ft,w in [(5,40,.5),(10,20,.5),(5,20,.5),(10,40,.5),(5,40,.7)]:
        n=f"{tag}|rm3 {fd}/{ft}/{w}"; e.run(n,{"type":"rm3","fb_docs":fd,"fb_terms":ft,"orig_weight":w},f"{tag}|bm25")
        if best is None or mean(e.pq[n]["ndcg@10"])>mean(e.pq[best]["ndcg@10"]): best=n
    e.run(f"{tag}|dense_prf",s({"judge":"none"},k=5),best)
    e.run(f"{tag}|dgqe_soft",s(),best)
    ctx.save_ce_cache()
print("total",round(time.time()-t),"s")
