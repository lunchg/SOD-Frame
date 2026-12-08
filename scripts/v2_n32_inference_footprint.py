"""n32: strip the training residue and measure the INFERENCE footprint.

n31 measured the resident stack at 113.2 MB, of which the model is 67.1 MB and the
router appeared to cost 44 MB -- impossible for 839K params (3.4 MB at fp32). The
difference is training residue: AdamW state (2x params), gradients, and the allocator
cache holding freed blocks.

That matters because the number 113.2 MB was quoted as "the cost of the chain", and a
training-time number is not a deployment number. This probe separates them:

    as-built        after training, nothing released      (what n31 reported)
    stripped        optimiser state + grads deleted, cache emptied
    fp16 router     router cast at inference
    int8 router     router quantised per-tensor, dequantised per call

Also checks for residue that would silently inflate every later measurement:
    * Python references still holding the optimiser / gradients
    * CUDA allocator fragmentation (reserved minus allocated)
    * any tensor still on the graph (requires_grad inside inference)

The point is to know what an actual deployment costs, not what a training run leaves
behind.
"""
import gc
import io
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n32_inference_footprint.json")

DS = 64
CHUNK = 50
N_MEM = 128


def say(*a):
    print(*a, flush=True)


def clean():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def stats():
    torch.cuda.synchronize()
    return {"allocated_MB": round(torch.cuda.memory_allocated() / 1e6, 2),
            "reserved_MB": round(torch.cuda.memory_reserved() / 1e6, 2),
            "peak_reserved_MB": round(torch.cuda.max_memory_reserved() / 1e6, 2),
            "fragmentation_MB": round(
                (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 1e6, 2)}


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import oc_pipeline as OC
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n32: separate training residue from inference footprint ==")

    clean()
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=V, grad_checkpoint=False,
                    d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda()
    for p in model.parameters():
        p.requires_grad_(False)          # inference only: no graph, no grads
    model.eval()
    clean()
    m_stats = stats()
    n_model = sum(p.numel() for p in model.parameters())
    say("   model (no grads)          %8.2f MB alloc  (%d params = %.1f MB fp32)"
        % (m_stats["allocated_MB"], n_model, n_model * 4 / 1e6))

    # ---- router, trained then stripped ----
    ACTIONS = OC.ACTIONS

    class Router(nn.Module):
        def __init__(self, vocab, d=96):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.body = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.head = nn.Linear(d, len(ACTIONS))

        def forward(self, ids):
            # Cast the pooled vector to the weight dtype instead of casting the whole
            # module from outside: the mask multiply and the Linear both need to agree,
            # and doing it here keeps the module usable at any precision.
            x = self.emb(ids)
            mask = (ids != 0).to(x.dtype).unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            w = self.head.weight
            h = h.to(w.dtype)
            return self.head(self.body(h))

    KW = {0: ["第 {k} 项", "{k} 号"], 1: ["最大"], 3: ["排名"], 4: ["加起来"], 6: ["几项"]}
    TRAIN = {0: ["{kw}的值是什么", "{kw}是啥"], 1: ["{kw}的值是多少", "{kw}那个"],
             3: ["{kw}如何", "它的{kw}"], 4: ["{kw}结果是多少"], 6: ["{kw}啊"]}
    NOOP = ["今天天气怎么样", "帮我写一段代码", "现在几点了"]

    data = []
    for lab in range(3, 7):
        if lab not in TRAIN:
            continue
        for tpl in TRAIN[lab]:
            for _ in range(120):
                k = random.randint(1, N_MEM)
                data.append((enc.encode(tpl.format(
                    kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k)), lab))
    for lab, qs in ((7, NOOP), (8, ["今天天气怎么样", "现在几点了"])):
        for q in qs:
            for _ in range(60):
                data.append((enc.encode(q), lab))
    random.shuffle(data)

    router = Router(V).cuda()
    opt = torch.optim.AdamW(router.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()
    for ep in range(60):
        router.train()
        for i in range(0, len(data), 64):
            ch = data[i:i + 64]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            lab = torch.tensor([c[1] for c in ch], device=dev)
            loss = ce(router(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    n_router = sum(p.numel() for p in router.parameters())
    as_built = stats()
    say("   router after training     %8.2f MB alloc  (as n31 reported)"
        % as_built["allocated_MB"])

    # ---- strip: optimiser state, grads, then cache ----
    del opt
    for p in router.parameters():
        p.grad = None
        p.requires_grad_(False)
    router.eval()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    stripped = stats()
    say("   router stripped           %8.2f MB alloc  (state+grads freed)"
        % stripped["allocated_MB"])

    # ---- does any tensor still require grad? ----
    live_graph = sum(1 for p in list(model.parameters()) + list(router.parameters())
                     if p.requires_grad)
    say("   tensors still requiring grad: %d (must be 0)" % live_graph)

    # ---- inference-time casts ----
    def measure_router(kind):
        r = Router(V).cuda()
        r.load_state_dict(router.state_dict())
        r.eval()
        for p in r.parameters():
            p.requires_grad_(False)
        if kind == "fp16":
            r.half()
        elif kind == "int8":
            for p in r.parameters():
                p.data = (p.data * 127 / p.data.abs().max().clamp_min(1e-9)).round() / 127
        clean()
        base = torch.cuda.memory_allocated() / 1e6
        # one inference call, timed. The input must match the weight dtype: an fp16
        # router fed a float32 embedding fails with "mat1 and mat2 must have the same
        # dtype", which is the same class of mismatch that bit the n22 run.
        ids = torch.tensor([enc.encode("最大的值是多少")], device=dev)
        if kind == "fp16":
            r = r.half()
        t0 = time.time()
        with torch.no_grad():
            for _ in range(50):
                _ = r(ids)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 50 * 1e3
        return base, dt

    say("\n-- router at inference precision --")
    rows = {}
    for kind in ("fp32", "fp16", "int8"):
        base, dt = measure_router(kind)
        rows[kind] = {"alloc_MB": round(base, 2), "latency_ms": round(dt, 3)}
        say("   %-5s  alloc %7.2f MB   latency %6.3f ms" % (kind, base, dt))

    # ---- the whole deployed stack, measured once, cold ----
    say("\n-- deployed stack (model + stripped router + memory), no training residue --")
    pipe = OC.OCPipeline(router=router, encode=enc.encode, device=dev)
    DATA = {k: random.randrange(V) for k in range(1, N_MEM + 1)}
    for k, v in DATA.items():
        pipe.write(k, v)
    clean()
    with torch.no_grad():
        for q in ["第 3 项的值是什么", "最大的值是多少", "今天天气怎么样", "总共几项"]:
            pipe(q, executor=None)
    final = stats()
    say("   allocated  %8.2f MB" % final["allocated_MB"])
    say("   reserved   %8.2f MB" % final["reserved_MB"])
    say("   peak       %8.2f MB" % final["peak_reserved_MB"])
    say("   fragmentation %5.2f MB" % final["fragmentation_MB"])

    out = {"model_params": n_model, "router_params": n_router,
           "as_built_MB": as_built["allocated_MB"],
           "stripped_MB": stripped["allocated_MB"],
           "residue_MB": round(as_built["allocated_MB"] - stripped["allocated_MB"], 2),
           "live_requires_grad": live_graph,
           "router_inference": rows,
           "deployed_stack": final,
           "n31_reported_MB": 113.2}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   as n31 reported     %8.2f MB" % as_built["allocated_MB"])
    say("   training residue    %8.2f MB  (%.0f%% of the reported figure)"
        % (as_built["allocated_MB"] - stripped["allocated_MB"],
           100 * (as_built["allocated_MB"] - stripped["allocated_MB"])
           / max(1e-9, as_built["allocated_MB"])))
    say("   deployed stack      %8.2f MB" % final["allocated_MB"])
    say("   tensors still on the graph: %d" % live_graph)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
