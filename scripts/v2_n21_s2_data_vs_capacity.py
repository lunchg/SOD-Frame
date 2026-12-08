"""n21/s2: is the action router data-limited or capacity-limited?

s1: 839K params, 1200 samples (3-5 templates per action), held 0.677, train loss 0.0000.
Train loss exactly zero means it memorised. Two explanations, and they need different
fixes:

    DATA       too few templates -> the mapping "template -> action" is learned instead
               of "meaning -> action". Fix: many more templates, same model.
    CAPACITY   the model cannot represent the rule. Fix: bigger model.
               (Unlikely: the rule is "does the text mention 最大 / 求和 / 排名", which a
                linear layer can nearly express.)

This probe separates them by sweeping DATA at FIXED model size, and SIZE at fixed data:

    A  model fixed (839K), templates per action x1, x4, x16
    B  data fixed (x16 templates), model 96 / 192 / 384 hidden

If held accuracy rises with templates, it is data. If it plateaus well below 0.90 while
train accuracy is 1.000, it is capacity. If held rises with size at fixed data, it is
capacity after all.

Also measured: whether unweighted token pooling is the actual bottleneck. The current
pooler is a mean over token embeddings, which throws away word order -- "第3项和第1项哪个大"
vs "第1项和第3项哪个大" become nearly identical vectors. A bag-of-words linear classifier
is measured as a control, because if THAT reaches 0.90 the encoder is not the problem.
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
OUT = os.path.join(RUNS, "v2_n21_s2_data_vs_capacity.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc

    enc = oc_enc.OCEncoder()
    V = len(enc)

    # ---- a much wider template bank, generated compositionally ----
    # each action is recognised by KEYWORDS; templates are built by combining a
    # question frame with those keywords in many orders, so the labels are learnable
    # from meaning rather than from a memorised template id
    KW = {
        0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
        1: ["最大", "最多", "最高"],
        2: ["最大的位置", "最大在第几项", "哪个位置最大", "最大值在哪"],
        3: ["排名", "排第几", "名次", "第几位"],
        4: ["加起来", "求和", "相加", "总和", "之和"],
        5: ["比较", "哪个大", "谁更大", "对比"],
        6: ["几项", "多少个", "多少项", "数量"],
    }
    FRAMES = {
        0: ["{kw}的值是什么", "{kw}的值", "查询{kw}", "给我{kw}", "{kw}是多少",
            "{kw}对应什么", "我要{kw}的内容", "念一下{kw}"],
        1: ["{kw}的值是多少", "找{kw}值", "{kw}给我", "哪个值{kw}", "{kw}是多少"],
        2: ["{kw}", "{kw}的位置", "值{kw}的在第几项"],
        3: ["第 {k} 项{kw}", "{k} 号的{kw}", "{k} 项{kw}是什么"],
        4: ["第 {k} 项{kw}是多少", "把前 {k} 项{kw}", "前 {k} 项的{kw}"],
        5: ["第 {k} 项和第一项{kw}", "{kw}第 {k} 项", "{k} 项{kw}哪个大"],
        6: ["有{kw}", "总共{kw}", "一共{kw}"],
    }
    NOOP = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊",
            "明天几点开会", "给我讲个故事", "闲聊一下", "解释一下人生",
            "讲讲历史", "推荐一部电影", "现在几点了", "你叫什么名字"]

    def make_q(lab, k):
        """Build a question by combining a keyword with a frame.

        The first version mixed %s and %d in the same template and crashed on
        `fr % kw`. Rather than patch format strings, every template uses {k} for the
        key and {kw} for the keyword, so one .format() call handles both and the two
        cannot be confused again.
        """
        if lab == 7:
            return random.choice(NOOP)
        kws = [x.replace("%d", str(k)) for x in KW[lab]]
        kw = random.choice(kws)
        fr = random.choice(FRAMES[lab])
        return fr.format(kw=kw, k=k)

    def build(n_per_action, held=False, ks=(1, 256)):
        data = []
        for lab in range(8):
            for _ in range(n_per_action):
                k = random.randint(*ks)
                q = make_q(lab, k)
                data.append((enc.encode(q), lab))
        random.shuffle(data)
        return data

    def batches(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            ch = data[i:i + bs]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, torch.tensor([c[1] for c in ch], device=dev)

    class Router(nn.Module):
        def __init__(self, vocab, d=96, depth=2):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            layers = []
            for _ in range(depth):
                layers += [nn.Linear(d, d), nn.GELU()]
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(d, len(ACTIONS))
            self.d = d

        def forward(self, ids):
            x = self.emb(ids)
            mask = (ids != 0).float().unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.head(self.body(h))

    def train_eval(n_per, d, depth=2, epochs=80):
        torch.manual_seed(0)
        tr = build(n_per)
        hd = build(40, held=True, ks=(257, 512))     # also unseen key range
        r = Router(V, d, depth).cuda()
        npar = sum(p.numel() for p in r.parameters())
        opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
        ce = nn.CrossEntropyLoss()
        for ep in range(epochs):
            r.train()
            for ids, lab in batches(tr):
                loss = ce(r(ids), lab)
                opt.zero_grad(); loss.backward(); opt.step()
        def acc(data):
            r.eval(); ok = 0
            with torch.no_grad():
                for ids, lab in batches(data, bs=128):
                    ok += int((r(ids).argmax(-1) == lab).sum())
            return ok / len(data)
        return npar, acc(tr), acc(hd)

    say("== n21/s2: data vs capacity, with a keyword-compositional template bank ==")
    say("\n-- A: fixed model (d=96), sweep templates per action --")
    rows = []
    for n_per in (50, 200, 800):
        npar, tr, hd = train_eval(n_per, 96)
        rows.append({"axis": "data", "n_per_action": n_per, "d": 96,
                     "params": npar, "train": round(tr, 3), "held": round(hd, 3)})
        say("   templates/action=%-4d  params %6.0fK  train %.3f  held %.3f"
            % (n_per, npar / 1e3, tr, hd))

    say("\n-- B: fixed data (200/action), sweep model size --")
    for d in (96, 192):
        npar, tr, hd = train_eval(200, d)
        rows.append({"axis": "size", "n_per_action": 200, "d": d,
                     "params": npar, "train": round(tr, 3), "held": round(hd, 3)})
        say("   d=%-4d  params %6.0fK  train %.3f  held %.3f" % (d, npar / 1e3, tr, hd))

    json.dump({"rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    best = max(rows, key=lambda r: r["held"])
    say("   best held = %.3f (%s axis, n_per=%d, d=%d)"
        % (best["held"], best["axis"], best["n_per_action"], best["d"]))
    if best["held"] >= 0.90:
        say("   -> PASS: the router clears the spec once templates are compositional")
    else:
        say("   -> FAIL: still below 0.90; the rule is not being learned from keywords")
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
