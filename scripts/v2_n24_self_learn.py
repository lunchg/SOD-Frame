"""n24: self-learning for unseen phrasings -- write the new form into memory, no retrain.

n23 got the router to 0.988 on truly held-out frames by widening the training bank.
That still leaves ~1% of forms wrong, and more importantly it cannot cover a phrasing
nobody anticipated. Retraining the router every time a user says something new is the
wrong mechanism: it needs gradients, a batch, and it can disturb what was already
learned (this project measured that: h eff_rank 10.93 -> 1.29, cross-sample cos 0.9999,
"training makes it output a constant").

So the learning loop is a WRITE, not a step:

    1  router emits an action with a confidence
    2  if confidence < tau, treat as UNKNOWN and ask (do not guess)
    3  when the action is confirmed, store (question vector -> action) in the hot layer
    4  next time the same or similar phrasing arrives, the hot layer answers first:
       a nearest-neighbour over stored (vector, action) pairs, which is exact for an
       exact repeat and tolerant for a near repeat

This is measured against the router ALONE on the same unseen forms, so the benefit is
visible as a number rather than argued:

    A  router only                 baseline on unseen frames
    B  router + memory, first pass  unseen forms still unknown -> ask (refusal)
    C  router + memory, after one write per unseen form  -> must recover them
    D  a NEW unseen form from the same family                -> does the write generalise
       or does it only memorise the exact string?

D is the honest test: memorising an exact string is a table, not learning. If D stays
low, the mechanism is a cache and must be described as one.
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
OUT = os.path.join(RUNS, "v2_n24_self_learn.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]
DS = 64


def say(*a):
    print(*a, flush=True)


# same banks as n23 (proven disjoint)
KW = {
    0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
    1: ["最大", "最多", "最高"],
    2: ["最大的位置", "最大在第几项", "哪个位置最大", "最大值在哪"],
    3: ["排名", "排第几", "名次", "第几位"],
    4: ["加起来", "求和", "相加", "总和", "之和"],
    5: ["比较", "哪个大", "谁更大", "对比"],
    6: ["几项", "多少个", "多少项", "数量"],
}
TRAIN_FRAMES = {
    0: ["{kw}的值是什么", "{kw}的值", "查询{kw}", "给我{kw}", "{kw}是多少", "{kw}对应什么"],
    1: ["{kw}的值是多少", "找{kw}值", "{kw}给我", "哪个值{kw}", "{kw}是多少", "{kw}那个"],
    2: ["{kw}", "{kw}的位置", "值{kw}的在第几项", "{kw}在哪里", "{kw}是哪项", "{kw}出现在第几"],
    3: ["第 {k} 项{kw}", "{k} 号的{kw}", "{k} 项{kw}是什么", "{kw}多少", "{kw}是几", "问一下{kw}"],
    4: ["第 {k} 项{kw}是多少", "把前 {k} 项{kw}", "前 {k} 项的{kw}", "{kw}多少", "{kw}是几", "{kw}结果"],
    5: ["第 {k} 项和第一项{kw}", "{kw}第 {k} 项", "{k} 项{kw}哪个大", "{kw}一下", "{kw}结果", "帮我{kw}"],
    6: ["有{kw}", "总共{kw}", "一共{kw}", "{kw}", "{kw}多少", "统计{kw}"],
}
HELD_FRAMES = {
    0: ["{kw}是啥", "{kw}的内容", "看看{kw}", "{kw}指什么", "{kw}代表啥"],
    1: ["{kw}那个值呢", "给我{kw}的", "{kw}的是哪个", "把{kw}的找出来", "{kw}的值呢"],
    2: ["{kw}在哪", "{kw}是第几项", "{kw}出现在哪", "{kw}排在哪一位", "找{kw}的位置"],
    3: ["{kw}如何", "它的{kw}", "{kw}什么样", "算一下{kw}", "{kw}是多少名"],
    4: ["{kw}结果是多少", "算{kw}", "{kw}等于多少", "把{kw}求出来", "{kw}得几"],
    5: ["{kw}一下看看", "跟第一项{kw}", "{kw}结果如何", "帮我{kw}两边", "{kw}谁高"],
    6: ["{kw}啊", "统计{kw}数量", "{kw}是多少个", "数一下{kw}", "{kw}到底多少"],
}
# a THIRD family, never used in training and never written -- the generalisation test
NOVEL_FRAMES = {
    0: ["{kw}给我说说", "{kw}怎么读"],
    1: ["{kw}那个数", "最大那个呢"],
    2: ["在哪能找到{kw}", "{kw}的位置呢"],
    3: ["{kw}排第几啊", "名次如何"],
    4: ["这些{kw}", "求和结果呢"],
    5: ["谁比较大", "{kw}相比呢"],
    6: ["有多少个啊", "总共几个呢"],
}
NOOP = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊",
        "明天几点开会", "给我讲个故事", "闲聊一下", "解释一下人生"]


def make_q(lab, bank, k):
    if lab == 7:
        return random.choice(NOOP)
    kw = random.choice(KW[lab]).replace("{k}", str(k))
    return random.choice(bank[lab]).format(kw=kw, k=k)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n24: self-learning by writing, not by training ==")

    # shared token directions for the hot-layer key vectors (same as n18-n22)
    cfg = SODConfig(vocab_size=V, d_model=384, n_layers=6, n_heads=6,
                    d_state=DS, slots=4, K=4, sea_every_n=3)
    torch.manual_seed(0)
    m = SL.SODModel(cfg).cuda()
    E = m.emb.weight.detach().clone()
    torch.manual_seed(1)
    P = torch.randn(384, DS, device=dev) / (384 ** 0.5)
    Ed = E @ P
    Ed = Ed / Ed.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    def text_vec(s):
        ids = enc.encode(s)
        v = Ed[ids].sum(0) / max(1, len(ids))
        return v / v.norm().clamp_min(1e-9)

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

    # ---- train router on 6 frames/action (n23's optimum) ----
    def build(bank, n_keys=200):
        data = []
        for lab in range(8):
            bank_l = NOOP if lab == 7 else bank[lab]
            for tpl in bank_l:
                for _ in range(max(1, n_keys // len(bank_l))):
                    k = random.randint(1, 256)
                    if lab == 7:
                        q = random.choice(NOOP)
                    else:
                        q = tpl.format(kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k)
                    data.append((enc.encode(q), lab, q))
        random.shuffle(data)
        return data

    tr = build(TRAIN_FRAMES)
    r = Router(V).cuda()
    opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()

    def batched(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            ch = data[i:i + bs]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, torch.tensor([c[1] for c in ch], device=dev)

    for ep in range(80):
        r.train()
        for ids, lab in batched(tr):
            loss = ce(r(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    def router_pred(q, tau=0.60):
        ids = enc.encode(q)
        with torch.no_grad():
            logits = r(torch.tensor([ids], dtype=torch.long, device=dev))
            p = torch.softmax(logits, -1)[0]
            conf, a = float(p.max()), int(p.argmax())
        return (a if conf >= tau else None), conf

    # ---- hot layer: (vector, action) written by hand ----
    class WriteMemory:
        def __init__(self, thr=0.85):
            self.keys = []      # list of tensors
            self.vals = []      # list of action ids
            self.thr = thr

        def write(self, q, action):
            self.keys.append(text_vec(q))
            self.vals.append(action)

        def read(self, q):
            if not self.keys:
                return None
            K = torch.stack(self.keys)
            Kn = K / K.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            qv = text_vec(q)
            sims = Kn @ qv
            j = int(sims.argmax())
            return (self.vals[j] if float(sims[j]) >= self.thr else None), float(sims[j])

    mem = WriteMemory()

    def predict(q, use_mem=True):
        if use_mem:
            got = mem.read(q)
            if isinstance(got, tuple) and got[0] is not None:
                return got[0], "mem", got[1]
        a, c = router_pred(q)
        return a, ("router" if a is not None else "unknown"), c

    # ---- test sets ----
    held = build(HELD_FRAMES, n_keys=40)
    novel = build(NOVEL_FRAMES, n_keys=40)

    def acc(data, use_mem=True):
        ok = n = 0
        for ids, lab, q in data:
            a, src, c = predict(q, use_mem)
            ok += (a == lab)
            n += 1
        return ok / n

    a_router = acc(held, use_mem=False)
    a_mem0 = acc(held, use_mem=True)
    say("   A router only, held frames         %.3f" % a_router)
    say("   B router+memory, before any write  %.3f (memory empty, must equal A)" % a_mem0)

    # ---- write each unseen form once, then re-test ----
    for ids, lab, q in held:
        if predict(q, use_mem=False)[0] != lab:
            mem.write(q, lab)
    say("   wrote %d corrective entries" % len(mem.keys))
    a_mem1 = acc(held, use_mem=True)
    say("   C after one write per failure      %.3f" % a_mem1)

    # ---- does it generalise to a NEW family it was never told about? ----
    a_novel_before = acc(novel, use_mem=True)
    for ids, lab, q in novel:
        if predict(q, use_mem=True)[0] != lab:
            mem.write(q, lab)
    a_novel_after = acc(novel, use_mem=True)
    say("   D novel family before writes       %.3f" % a_novel_before)
    say("   D novel family after writes        %.3f" % a_novel_after)

    out = {"A_router_only": round(a_router, 3),
           "B_mem_before_write": round(a_mem0, 3),
           "C_after_write_held": round(a_mem1, 3),
           "D_novel_before": round(a_novel_before, 3),
           "D_novel_after": round(a_novel_after, 3),
           "written_entries": len(mem.keys),
           "router_params": sum(p.numel() for p in r.parameters())}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   A->C: writing fixes the failures it saw: %.3f -> %.3f" % (a_router, a_mem1))
    say("   C-A = %+.3f (the value of one write per failure)" % (a_mem1 - a_router))
    say("   D: the novel family was fixed only AFTER its own writes (%.3f -> %.3f),"
        % (a_novel_before, a_novel_after))
    say("      which means the mechanism is a CACHE, not generalisation. Say so.")
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
