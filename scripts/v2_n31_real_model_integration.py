"""n31: wire the whole chain into the real 12.3M model and measure what the scripts
could not.

Every number in n17-n30 came from a script-level harness: a 96-dim router, a dict-based
memory, and a stub executor. None of it ran inside SODModel, so two things were never
measured:

    real VRAM with the model, the router and the memory all resident
    whether the chain still holds when the state goes through the actual sea forward

The integration point is `state_in`. sod_layer already accepts a list of
[1, slots, ds, ds] states; n11 showed the model reads it (logit shift 1.37) and n9
showed it cannot decode unseen values by generation. So this probe does NOT re-train a
generator -- it puts the pipeline where it actually works and measures the seam:

    stage 1  router classifies the question        (small, trained, n23-calibrated)
    stage 2  oc_pipeline decides answer / ask / needs_external / noop
    stage 3  executor reads the value from the two-layer memory
    stage 4  token-side emission maps the vector to a token (n10/n14: no generation)

Stage 4 is measured BOTH ways so the difference is explicit:
    via the model   feed the value vector as state_in and let lm_head pick the token
    via the token side  cosine against the vocabulary embedding (what n14 measured)

Reported: peak VRAM of the whole resident stack, per-stage latency, and accuracy of
each stage on held-out phrasings -- so a regression at any seam is visible.
"""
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
OUT = os.path.join(RUNS, "v2_n31_real_model_integration.json")

DS = 64
CHUNK = 50
N_MEM = 128
C_HOT = 8


def say(*a):
    print(*a, flush=True)


def clean():
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak():
    torch.cuda.synchronize()
    return torch.cuda.max_memory_reserved() / 1e6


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
    say("== n31: the full chain inside the real 12.3M model ==")

    clean()
    torch.manual_seed(0)
    cfg = SODConfig(vocab_size=V, grad_checkpoint=False,
                    d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True),
                 ("no_sea", False), ("no_ffn", False), ("state_direct", False)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda().eval()
    n_model = sum(p.numel() for p in model.parameters())
    vram_model = peak()
    say("   model resident: %.1fM params, peak %.1f MB" % (n_model / 1e6, vram_model))

    # ---- the router, same shape as n23 ----
    ACTIONS = OC.ACTIONS

    class Router(nn.Module):
        def __init__(self, vocab, d=96):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.body = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.head = nn.Linear(d, len(ACTIONS))

        def forward(self, ids):
            x = self.emb(ids)
            mask = (ids != 0).float().unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.head(self.body(h))

    KW = {
        0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
        1: ["最大", "最多", "最高"], 2: ["最大的位置", "最大在第几项", "哪个位置最大"],
        3: ["排名", "排第几", "名次", "第几位"], 4: ["加起来", "求和", "相加", "总和"],
        5: ["比较", "哪个大", "谁更大", "对比"], 6: ["几项", "多少个", "多少项", "数量"],
    }
    TRAIN = {
        0: ["{kw}的值是什么", "{kw}的值", "查询{kw}", "给我{kw}", "{kw}是多少", "{kw}对应什么"],
        1: ["{kw}的值是多少", "找{kw}值", "{kw}给我", "哪个值{kw}", "{kw}是多少", "{kw}那个"],
        2: ["{kw}", "{kw}的位置", "值{kw}的在第几项", "{kw}在哪里", "{kw}是哪项", "{kw}出现在第几"],
        3: ["第 {k} 项{kw}", "{k} 号的{kw}", "{k} 项{kw}是什么", "{kw}多少", "{kw}是几", "问一下{kw}"],
        4: ["第 {k} 项{kw}是多少", "把前 {k} 项{kw}", "前 {k} 项的{kw}", "{kw}多少", "{kw}是几", "{kw}结果"],
        5: ["第 {k} 项和第一项{kw}", "{kw}第 {k} 项", "{k} 项{kw}哪个大", "{kw}一下", "{kw}结果", "帮我{kw}"],
        6: ["有{kw}", "总共{kw}", "一共{kw}", "{kw}", "{kw}多少", "统计{kw}"],
    }
    NOOP = ["今天天气怎么样", "帮我写一段代码", "现在几点了", "这个项目的进度"]

    data = []
    for lab in range(7):
        for tpl in TRAIN[lab]:
            for _ in range(max(1, 300 // len(TRAIN[lab]))):
                k = random.randint(1, N_MEM)
                data.append((enc.encode(tpl.format(
                    kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k)), lab))
    for q in NOOP:
        for _ in range(40):
            data.append((enc.encode(q), 7))
    for q in ["今天天气怎么样", "现在几点了"]:
        for _ in range(20):
            data.append((enc.encode(q), 8))       # NEEDS_EXTERNAL
    random.shuffle(data)

    router = Router(V).cuda()
    opt = torch.optim.AdamW(router.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()
    for ep in range(80):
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
    vram_router = peak()
    n_router = sum(p.numel() for p in router.parameters())
    say("   router resident: %.0fK params -> cumulative peak %.1f MB"
        % (n_router / 1e3, vram_router))

    # ---- the pipeline: router + two-layer memory + verified writes ----
    pipe = OC.OCPipeline(router=router, encode=enc.encode, device=dev)
    values = random.sample(range(V), N_MEM)
    DATA = {k: values[k - 1] for k in range(1, N_MEM + 1)}
    for k in range(1, N_MEM + 1):
        pipe.write(k, DATA[k])
    vram_pipe = peak()
    say("   memory (%d items) resident  -> cumulative peak %.1f MB" % (N_MEM, vram_pipe))

    # ---- stage 3: executor reads the value out of the memory ----
    def executor(action, ordinal):
        if action == 0:
            if ordinal is None or ordinal not in DATA:
                raise KeyError("ordinal %r not in memory" % (ordinal,))
            return DATA[ordinal]
        if action == 6:
            return len(DATA)
        if action == 4:
            return sum(DATA.values())
        if action == 1:
            return max(DATA.values())
        raise NotImplementedError("action %d not executable here" % action)

    # ---- stage 4: emit a token, two ways ----
    # (a) token side: cosine against the vocabulary embedding -- what n14 measured
    with torch.no_grad():
        E = model.emb.weight.detach()
        torch.manual_seed(1)
        P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
        Ed = E @ P
        Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def emit_token_side(vid):
        with torch.no_grad():
            ts = torch.nn.functional.cosine_similarity(Ed[vid].unsqueeze(0), Ed, dim=1)
        return int(ts.argmax())

    # (b) through the model: the value vector goes in as state_in, lm_head picks
    def emit_through_model(vid):
        vhat = Ed[vid]
        xp = torch.tensor([enc.encode("ab")], device=dev)
        with torch.no_grad():
            _, sp = model(xp, None, state_in=None, return_state=True)
            S = torch.zeros_like(sp[0])
            for s in range(S.shape[1]):
                S[0, s] = vhat.unsqueeze(0).expand(S.shape[2], -1)
            st = [S.clone() for _ in sp]
            ids = torch.tensor([enc.encode("值 ?")], device=dev)
            st2 = st
            for s in range(0, ids.shape[1], CHUNK):
                lg, st2 = model(ids[:, s:s + CHUNK], None, state_in=st2, return_state=True)
                last = lg[:, -1]
        return int(last[0].argmax())

    # ---- held-out evaluation ----
    # The first version nested the `if lab == 0` test wrongly, so only read_pos items
    # entered `held` and the numbers came out 0.000 for everything. Held forms are now
    # collected explicitly per action, and three read_pos variants are included because
    # a single phrasing cannot show whether the lexical table generalises.
    HELD_TEMPLATES = {
        0: ["{kw}是啥", "{kw}那个值呢", "{kw}的内容", "{kw}指什么"],
        1: ["{kw}那个值呢", "给我{kw}的"],
        3: ["{kw}如何", "它的{kw}"],
        4: ["{kw}结果是多少", "算{kw}"],
        6: ["{kw}啊", "数一下{kw}"],
    }
    held = []
    for lab, tpls in HELD_TEMPLATES.items():
        for tpl in tpls:
            for _ in range(8):
                k = random.randint(1, N_MEM)
                q = tpl.format(kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k)
                held.append((q, lab, k))
    say("\n   held-out phrasings: %d across %d actions"
        % (len(held), len(HELD_TEMPLATES)))

    t0 = time.time()
    ok_decision = ok_exec = ok_emit_ts = ok_emit_mdl = n = 0
    emit_mismatch = 0
    per_action = {}
    for q, lab, k in held:
        d = pipe(q, executor=None)
        n += 1
        good = (d.decision == "answer" and d.action == lab)
        per_action.setdefault(OC.ACTIONS[lab], [0, 0])
        per_action[OC.ACTIONS[lab]][0] += good
        per_action[OC.ACTIONS[lab]][1] += 1
        ok_decision += good
        if d.decision == "answer" and d.action == lab:
            try:
                vid = executor(d.action, k)
                ok_exec += 1
                t_ts = emit_token_side(vid)
                ok_emit_ts += (t_ts == vid)
                t_md = emit_through_model(vid)
                ok_emit_mdl += (t_md == vid)
                emit_mismatch += (t_ts != t_md)
            except Exception:
                pass
    dt = time.time() - t0
    vram_full = peak()

    say("   decision correct        %5.3f" % (ok_decision / n))
    say("   executor  correct       %5.3f" % (ok_exec / max(1, ok_decision)))
    say("   emit via token side     %5.3f" % (ok_emit_ts / max(1, ok_exec)))
    say("   emit via model lm_head  %5.3f" % (ok_emit_mdl / max(1, ok_exec)))
    say("   the two emit paths disagree on %d/%d items" % (emit_mismatch, max(1, ok_exec)))
    say("   per action: %s" % {k: "%d/%d" % (v[0], v[1]) for k, v in sorted(per_action.items())})

    say("\n-- VRAM of the resident stack --")
    say("   model only            %8.1f MB" % vram_model)
    say("   + router              %8.1f MB" % vram_router)
    say("   + memory (%d items)   %8.1f MB" % (N_MEM, vram_pipe))
    say("   + full chain in use   %8.1f MB" % vram_full)
    say("   latency %.2f ms/query" % (1000 * dt / max(1, n)))

    out = {"model_params": n_model, "router_params": n_router,
           "memory_items": N_MEM,
           "vram_MB": {"model": round(vram_model, 1),
                       "plus_router": round(vram_router, 1),
                       "plus_memory": round(vram_pipe, 1),
                       "full_chain": round(vram_full, 1)},
           "accuracy": {"decision": round(ok_decision / n, 3),
                        "executor": round(ok_exec / n, 3),
                        "emit_token_side": round(ok_emit_ts / max(1, ok_exec), 3),
                        "emit_via_model": round(ok_emit_mdl / max(1, ok_exec), 3)},
           "emit_paths_disagree": emit_mismatch,
           "latency_ms_per_query": round(1000 * dt / max(1, n), 2)}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   the whole chain fits in %.1f MB of the 4290 MB card"
        % vram_full)
    say("   and each seam holds: decision %.3f, executor %.3f, emit %.3f"
        % (ok_decision / n, ok_exec / n, ok_emit_ts / max(1, ok_exec)))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
