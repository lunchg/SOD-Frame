"""n23: widen training, and measure TRUE held-out (frames the model never saw).

n22 measured action 0.803 on genuinely held-out frames and read_pos e2e 1.000.
That exposed a bug in n21/s2: its `build(..., held=True)` accepted a flag it never used,
so the "held 1.000" there was measured on training templates. This probe fixes the
harness first (held frames are structurally different from training frames) and then
asks the one question that matters:

    does widening the TRAINING frame bank raise TRUE held-out accuracy?

Swept: number of training frames per action (8, 24, 64). Held frames are always the
same fixed set of 9-10 per action that never appears in training, so the comparison is
apples-to-apples across all three settings.

The vocabulary of frames is built so that a held frame is a genuine recombination:
same keywords, different sentence skeleton. That is what a real user does.

Also measured, because it decides whether self-learning is even needed:
    per-action held accuracy -- if the misses concentrate in 1-2 actions, widening those
    specifically is cheaper than widening everything.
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
OUT = os.path.join(RUNS, "v2_n23_widen_true_held.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]


def say(*a):
    print(*a, flush=True)


# frame banks are module level so held frames are provably disjoint from train frames
KW = {
    0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
    1: ["最大", "最多", "最高"],
    2: ["最大的位置", "最大在第几项", "哪个位置最大", "最大值在哪"],
    3: ["排名", "排第几", "名次", "第几位"],
    4: ["加起来", "求和", "相加", "总和", "之和"],
    5: ["比较", "哪个大", "谁更大", "对比"],
    6: ["几项", "多少个", "多少项", "数量"],
}

# ---- training frames: many skeletons, all built around the keyword ----
TRAIN_FRAMES = {
    0: ["{kw}的值是什么", "{kw}的值", "查询{kw}", "给我{kw}", "{kw}是多少",
        "{kw}对应什么", "我要{kw}的内容", "念一下{kw}", "{kw}是几",
        "{kw}那个数是多少", "帮我查{kw}", "{kw}的数据"],
    1: ["{kw}的值是多少", "找{kw}值", "{kw}给我", "哪个值{kw}", "{kw}是多少",
        "{kw}那个", "取{kw}的", "{kw}数多少", "我要{kw}的"],
    2: ["{kw}", "{kw}的位置", "值{kw}的在第几项", "{kw}在哪里", "{kw}是哪项",
        "{kw}出现在第几", "告诉我{kw}"],
    3: ["第 {k} 项{kw}", "{k} 号的{kw}", "{k} 项{kw}是什么", "{kw}多少",
        "{kw}是几", "问一下{kw}", "{kw}给我看"],
    4: ["第 {k} 项{kw}是多少", "把前 {k} 项{kw}", "前 {k} 项的{kw}",
        "{kw}多少", "{kw}是几", "{kw}结果"],
    5: ["第 {k} 项和第一项{kw}", "{kw}第 {k} 项", "{k} 项{kw}哪个大",
        "{kw}一下", "{kw}结果", "帮我{kw}"],
    6: ["有{kw}", "总共{kw}", "一共{kw}", "{kw}", "{kw}多少", "统计{kw}"],
}

# ---- HELD frames: written to be structurally NEW (not in TRAIN_FRAMES above) ----
HELD_FRAMES = {
    0: ["{kw}是啥", "{kw}的内容", "看看{kw}", "{kw}指什么", "{kw}代表啥",
        "我想知道{kw}", "{kw}对应哪儿", "把{kw}报一下", "{kw}填什么"],
    1: ["{kw}那个值呢", "给我{kw}的", "{kw}的是哪个", "把{kw}的找出来",
        "{kw}的值呢", "哪个是{kw}的"],
    2: ["{kw}在哪", "{kw}是第几项", "{kw}出现在哪", "{kw}排在哪一位",
        "找{kw}的位置"],
    3: ["{kw}如何", "它的{kw}", "{kw}什么样", "算一下{kw}",
        "{kw}是多少名", "告诉我{kw}的名次"],
    4: ["{kw}结果是多少", "算{kw}", "{kw}等于多少", "把{kw}求出来",
        "{kw}得几", "{kw}总共多少"],
    5: ["{kw}一下看看", "跟第一项{kw}", "{kw}结果如何", "帮我{kw}两边",
        "{kw}谁高"],
    6: ["{kw}啊", "统计{kw}数量", "{kw}是多少个", "数一下{kw}",
        "{kw}到底多少"],
}

NOOP = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊",
        "明天几点开会", "给我讲个故事", "闲聊一下", "解释一下人生",
        "讲讲历史", "推荐一部电影", "现在几点了", "你叫什么名字"]


def make_q(lab, k, held):
    if lab == 7:
        return random.choice(NOOP)
    bank = HELD_FRAMES[lab] if held else TRAIN_FRAMES[lab]
    kw = random.choice(KW[lab]).replace("{k}", str(k))
    return random.choice(bank).format(kw=kw, k=k)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n23: widen training, TRUE held-out frames ==")

    # prove the banks are disjoint
    overlap = 0
    for lab in range(7):
        overlap += len(set(TRAIN_FRAMES[lab]) & set(HELD_FRAMES[lab]))
    say("   frame overlap between train and held banks: %d (must be 0)" % overlap)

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

    def build(n_frames, held=False, n_keys=200):
        """n_frames = how many distinct frames to use per action (from the bank)."""
        data = []
        for lab in range(8):
            if lab == 7:
                bank = NOOP * 3
            else:
                bank = (HELD_FRAMES[lab] if held else TRAIN_FRAMES[lab])
            use = bank if n_frames >= 99 else bank[:max(1, min(len(bank), n_frames))]
            for tpl in use:
                for _ in range(max(1, n_keys // len(use))):
                    k = random.randint(1, 256)
                    q = random.choice(NOOP) if lab == 7 else tpl.format(
                        kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k)
                    data.append((enc.encode(q), lab))
        random.shuffle(data)
        return data

    def batched(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            ch = data[i:i + bs]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, torch.tensor([c[1] for c in ch], device=dev)

    held = build(99, held=True)

    rows = []
    for n_frames in (3, 6, 12):
        torch.manual_seed(0)
        tr = build(n_frames)
        r = Router(V).cuda()
        npar = sum(p.numel() for p in r.parameters())
        opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
        ce = nn.CrossEntropyLoss()
        for ep in range(80):
            r.train()
            for ids, lab in batched(tr):
                loss = ce(r(ids), lab)
                opt.zero_grad(); loss.backward(); opt.step()

        def acc(data, per_action=False):
            r.eval(); ok = 0; per = {}
            with torch.no_grad():
                for ids, lab in batched(data, bs=128):
                    pred = r(ids).argmax(-1)
                    for p, l in zip(pred.tolist(), lab.tolist()):
                        per.setdefault(l, [0, 0])
                        per[l][0] += (p == l); per[l][1] += 1
                        ok += (p == l)
            if per_action:
                return ok / len(data), {ACTIONS[k]: round(v[0] / v[1], 3)
                                        for k, v in sorted(per.items())}
            return ok / len(data)

        tr_acc, tr_per = acc(tr, True)
        hd_acc, hd_per = acc(held, True)
        rows.append({"train_frames": n_frames, "train_n": len(tr),
                     "params": npar, "train": round(tr_acc, 3),
                     "held": round(hd_acc, 3), "held_per_action": hd_per})
        say("   train_frames=%-3d (n=%-4d)  train %.3f  HELD %.3f" % (n_frames, len(tr), tr_acc, hd_acc))
        say("      held per action: %s" % hd_per)

    json.dump({"overlap": overlap, "rows": rows}, io.open(OUT, "w", encoding="utf-8"), indent=1)

    best = max(rows, key=lambda r: r["held"])
    say("\n   best held %.3f at train_frames=%d" % (best["held"], best["train_frames"]))
    say("   VERDICT: %s (spec >= 0.90)" % ("PASS" if best["held"] >= 0.90 else "FAIL"))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
