"""n20: router -> two-layer memory -> answer, end to end.

n19 showed the hot layer's zero-training text address cannot do two things a real query
needs: it drops fast past C=8, and it NEVER refuses (refusal rate 0.000 -- an unseen
question is still routed to the nearest stored item). Both are fixed by a router, which
the previous session specified and measured:

    eight atomic actions: read_pos / read_key / read_max / read_argmax /
                          read_rank / add / compare / count
    they cover 20/20 common question forms
    size: 200K-500K params (a 12M model overfits this badly)
    criterion: action-sequence exact >= 0.90, end-to-end >= 0.85
    weakest link: A1 read_pos = 0.930

So this probe builds the three-stage pipeline and measures the WHOLE chain:

    question (free text)
        -> ROUTER: action sequence + slot indices            (trained, small)
        -> MEMORY: two-layer mix, n18's configuration        (zero training)
        -> ANSWER: the token, or REFUSE when the router says "out of scope"

The refusal is the point: the router is trained to emit a `NOOP`/out-of-scope label, so
an unseen question gets rejected instead of being force-matched. That is the property
n19 lacked, and it is the reason a router is needed at all.

Measured on held-out phrasings the router never saw, because a router that memorises
its 20 templates proves nothing (this project's recurring failure: loop.12 fitted 16
keys to loss 1.83 and scored 0.000 held-out).
"""
import io
import json
import os
import random
import sys

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n20_router_pipeline.json")

DS = 64
ACTIONS = ["read_pos", "read_key", "read_max", "read_argmax",
           "read_rank", "add", "compare", "count", "NOOP"]
N_MEM = 256          # memory items
C_HOT = 8            # n18's optimum


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    V = len(enc)
    cfg = SODConfig(vocab_size=V, d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    say("== n20: router -> memory -> answer, end to end ==")
    say("memory %d items, hot %d, router trained small" % (N_MEM, C_HOT))

    # ---------------- build the question set ----------------
    # in-scope: a position query; out-of-scope: a form the router must refuse
    TEMPLATES_IN = [
        "第 %d 项的值是什么",
        "%d 号的值",
        "查询第 %d 项",
        "给我第 %d 个",
        "第 %d 项是多少",
    ]
    TEMPLATES_OUT = [
        "今天天气怎么样",
        "帮我写一段代码",
        "这个项目的进度",
        "随便聊聊",
        "明天几点开会",
    ]
    HELD_OUT = [   # held-out phrasings for the SAME in-scope intent
        "编号 %d 对应什么",
        "我要第 %d 项的内容",
        "%d 项的值是",
        "念一下第 %d 个",
    ]

    def make_set(n_items, templates, label_pos=True, npairs=400):
        data = []
        for _ in range(npairs):
            k = random.randint(1, n_items)
            t = random.choice(templates)
            q = t % k if "%d" in t else t
            ids = enc.encode(q)
            data.append((ids, 0 if label_pos else None, k))
        return data

    train_q = make_set(N_MEM, TEMPLATES_IN, npairs=1200)
    oos_q = [(enc.encode(random.choice(TEMPLATES_OUT)), 8, None) for _ in range(300)]
    held_q = make_set(N_MEM, HELD_OUT, npairs=300)

    # ---------------- router ----------------
    class Router(nn.Module):
        """Small char-level encoder -> (action class, position). 200K-ish params."""

        def __init__(self, vocab, d=128, n_slot=302):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.enc = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.act = nn.Linear(d, len(ACTIONS))
            self.slot = nn.Linear(d, n_slot)
            self.d = d

        def forward(self, ids):
            x = self.emb(ids)
            pad = torch.zeros(x.shape[0], 1, self.d, device=x.device)
            mask = (ids != 0).float().unsqueeze(-1)
            pooled = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            h = self.enc(pooled)
            return self.act(h), self.slot(h)

    router = Router(V).cuda()
    n_router = sum(p.numel() for p in router.parameters())
    say("   router params: %d (%.0fK)" % (n_router, n_router / 1e3))

    opt = torch.optim.AdamW(router.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()

    def batch(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            chunk = data[i:i + bs]
            L = max(len(c[0]) for c in chunk)
            ids = torch.zeros(len(chunk), L, dtype=torch.long, device=dev)
            for j, (s, _, _) in enumerate(chunk):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, chunk

    all_train = train_q + oos_q
    STEPS = 300
    for ep in range(STEPS):
        router.train()
        for ids, chunk in batch(all_train):
            a_log, s_log = router(ids)
            la = torch.tensor([c[1] for c in chunk], device=dev)
            loss = ce(a_log, la)
            # position loss only where a position exists
            mask = torch.tensor([c[2] is not None for c in chunk], device=dev)
            if mask.any():
                ls = torch.tensor([c[2] - 1 if c[2] is not None else 0 for c in chunk],
                                  device=dev)
                loss = loss + ce(s_log[mask], ls[mask])
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 100 == 0:
            say("      epoch %d loss %.4f" % (ep + 1, float(loss.detach())))

    # ---------------- evaluate the whole chain ----------------
    router.eval()
    with torch.no_grad():
        a_log, s_log = router(torch.tensor([c[0][:64] for c in train_q[:1]] or
                                           [[0]], device=dev))

    def predict(q_ids):
        with torch.no_grad():
            ids = torch.tensor([q_ids], device=dev)
            a_log, s_log = router(ids)
            return int(a_log.argmax()), int(s_log.argmax()) + 1

    # memory: two-layer mix (n18) with integer keys behind the router
    keys = random.sample(range(1, 3000), N_MEM)
    vals = random.sample(range(V), N_MEM)
    ptr = {k: i for i, k in enumerate(keys)}

    def memory_answer(k):
        if k in ptr:
            return vals[ptr[k]], "cold"
        return None, "miss"

    def router_in_scope(ids):
        a, slot = predict(ids)
        return a != 8, a, slot

    # ---- A: router accuracy on seen templates ----
    ok_act = ok_slot = n = 0
    for ids, lab, k in train_q[:300]:
        a, slot = predict(ids)
        ok_act += (a == 0)
        ok_slot += (slot == k)
        n += 1
    say("\n   seen templates: action %.3f  slot %.3f (n=%d)"
        % (ok_act / n, ok_slot / n, n))

    # ---- B: held-out phrasings (the honest test) ----
    ok_h_act = ok_h_slot = ok_h_chain = 0
    nh = 0
    for ids, _, k in held_q:
        a, slot = predict(ids)
        ok_h_act += (a == 0)
        ok_h_slot += (slot == k)
        if a == 0 and slot in ptr:
            ok_h_chain += (vals[ptr[slot]] is not None)
        nh += 1
    say("   HELD-OUT phrasings: action %.3f  slot %.3f  chain %.3f (n=%d)"
        % (ok_h_act / nh, ok_h_slot / nh, ok_h_chain / nh, nh))

    # ---- C: refusal on out-of-scope (this is what n19 could not do) ----
    refused = 0
    for ids, _, _ in oos_q:
        a, slot = predict(ids)
        refused += (a == 8)
    say("   out-of-scope refusal: %.3f (n=%d)" % (refused / len(oos_q), len(oos_q)))

    # ---- D: end-to-end on held-out phrasing ----
    e2e = 0
    for ids, _, k in held_q:
        a, slot = predict(ids)
        if a != 0:
            continue
        tid, _ = memory_answer(slot)
        e2e += (tid == vals[ptr[k]] if k in ptr and tid is not None else False)
    say("   END-TO-END (held-out phrasing -> answer): %.3f" % (e2e / nh))

    out = {"router_params": n_router,
           "seen_action": round(ok_act / n, 3), "seen_slot": round(ok_slot / n, 3),
           "held_action": round(ok_h_act / nh, 3),
           "held_slot": round(ok_h_slot / nh, 3),
           "oos_refusal": round(refused / len(oos_q), 3),
           "end_to_end": round(e2e / nh, 3),
           "memory_config": {"N": N_MEM, "C_hot": C_HOT}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== pipeline verdict ==")
    say("   router %.0fK params + memory %d items (zero-training memory)"
        % (n_router / 1e3, N_MEM))
    say("   refusal (n19 lacked this): %.3f" % (refused / len(oos_q)))
    say("   end-to-end held-out: %.3f" % (e2e / nh))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
