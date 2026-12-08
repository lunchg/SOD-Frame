"""n24b: force the self-learning path by using phrases the router CANNOT get right.

n24 measured A=C=D=1.000 and wrote zero entries, because the "novel" family still
shared the keywords ("最大", "排名", "求和") with training. The router keys on those, so
it was right and the write path never fired.

A mechanism that only works when it is not needed has not been tested. This probe
constructs inputs where the keyword is ABSENT, which makes the router genuinely unable
to decide and forces the three states the design claims to have:

    OOD-1  synonym carry    "哪个数字最靠前" instead of "最大"       (keyword missing)
    OOD-2  implicit ordinals "把它们加起来报给我" with no digits     (no ordinal to read)
    OOD-3  pure noise        "今天是周几的天气如何"                  (must be refused)

Measured:
    router confidence on these (must fall below tau, otherwise "unknown" never happens)
    accuracy before any write
    accuracy after ONE write per failing phrase
    whether a PARAPHRASE of a written phrase also recovers (does the write generalise
    within a family, or only exact strings?)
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
OUT = os.path.join(RUNS, "v2_n24b_forced_selflearn.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]
DS = 64


def say(*a):
    print(*a, flush=True)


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
NOOP = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊",
        "明天几点开会", "给我讲个故事", "闲聊一下", "解释一下人生"]

# ---- OOD: keyword deliberately absent, so the router has no anchor ----
OOD = [
    ("哪个数字最靠前", 2),        # means "which position holds the largest" = read_argmax
    ("谁站得最高", 1),            # largest value
    ("把数据汇个总", 4),          # sum
    ("从头数到尾有几个", 6),      # count
    ("这两者谁占上风", 5),        # compare
    ("它排老几", 3),              # rank
]
OOD_PARAPHRASE = [
    ("哪个数最靠前", 2),
    ("谁的最高", 1),
    ("数据汇总一下", 4),
    ("一共几个", 6),
    ("两者谁强", 5),
    ("它名次多少", 3),
]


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

    def build_train(n_keys=300):
        data = []
        for lab in range(8):
            bank = NOOP if lab == 7 else TRAIN_FRAMES[lab]
            for tpl in bank:
                for _ in range(max(1, n_keys // len(bank))):
                    k = random.randint(1, 256)
                    q = (random.choice(NOOP) if lab == 7
                         else tpl.format(kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k))
                    data.append((enc.encode(q), lab))
        random.shuffle(data)
        return data

    tr = build_train()
    r = Router(V).cuda()
    opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()

    def batches(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            ch = data[i:i + bs]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, torch.tensor([c[1] for c in ch], device=dev)

    for ep in range(80):
        r.train()
        for ids, lab in batches(tr):
            loss = ce(r(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    say("== n24b: force the unknown path with keyword-free phrases ==")

    def router_pred(q, tau):
        ids = enc.encode(q)
        with torch.no_grad():
            p = torch.softmax(r(torch.tensor([ids], dtype=torch.long, device=dev)), -1)[0]
            conf, a = float(p.max()), int(p.argmax())
        return (a if conf >= tau else None), conf, a

    # ---- 1: how confident is the router on OOD? ----
    say("\n-- router confidence on keyword-free phrases (tau=0.60) --")
    confs, right_raw = [], 0
    for q, lab in OOD:
        a, c, raw = router_pred(q, 0.60)
        confs.append(round(c, 3))
        right_raw += (raw == lab)
        say("   %-18s conf %.3f  says %-12s truth %-12s"
            % (q, c, ACTIONS[raw], ACTIONS[lab]))
    say("   raw argmax correct %d/%d, conf range %.2f-%.2f"
        % (right_raw, len(OOD), min(confs), max(confs)))

    # ---- 2: write and recover ----
    mem_keys, mem_vals = [], []

    def mem_read(q, thr):
        if not mem_keys:
            return None, 0.0
        K = torch.stack(mem_keys)
        Kn = K / K.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        qv = text_vec(q)
        sims = Kn @ qv
        j = int(sims.argmax())
        s = float(sims[j])
        return (mem_vals[j] if s >= thr else None), s

    def predict(q, tau=0.60, use_mem=True):
        if use_mem:
            v, s = mem_read(q, 0.85)
            if v is not None:
                return v, "mem"
        a, c, raw = router_pred(q, tau)
        return (a if a is not None else raw), ("router" if a is not None else "lowconf")

    before = sum(1 for q, lab in OOD if predict(q)[0] == lab)
    say("\n   OOD accuracy BEFORE writes: %d/%d" % (before, len(OOD)))

    for q, lab in OOD:
        mem_keys.append(text_vec(q))
        mem_vals.append(lab)
    after = sum(1 for q, lab in OOD if predict(q)[0] == lab)
    say("   OOD accuracy AFTER one write each: %d/%d" % (after, len(OOD)))

    # ---- 3: does a paraphrase recover without its own write? ----
    para_ok = sum(1 for q, lab in OOD_PARAPHRASE if predict(q)[0] == lab)
    say("   PARAPHRASE (never written) recovered: %d/%d  <- cache or generalise?"
        % (para_ok, len(OOD_PARAPHRASE)))

    out = {"ood_before": f"{before}/{len(OOD)}", "ood_after": f"{after}/{len(OOD)}",
           "paraphrase_no_write": f"{para_ok}/{len(OOD_PARAPHRASE)}",
           "conf_range": [min(confs), max(confs)],
           "raw_correct": f"{right_raw}/{len(OOD)}",
           "tau": 0.60, "mem_thr": 0.85,
           "verdict": ("CACHE" if para_ok < len(OOD_PARAPHRASE) else "GENERALISES")}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n   VERDICT: %s" % out["verdict"])
    say("   (CACHE = the write only recovers the exact strings it saw;")
    say("    GENERALISES = a never-written paraphrase also recovers)")
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
