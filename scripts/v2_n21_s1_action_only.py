"""n21 step 1 of the incremental fix: router outputs the ACTION ONLY.

n20 measured:
    out-of-scope refusal  1.000        good
    action (seen)         1.000        good
    slot/position (seen)  0.743        bad
    slot/position (held)  0.463        bad
    end-to-end (held)     0.027        bad

The previous session's spec says why: the weakest link it measured was `A1 read_pos`
at 0.930, and its conclusion was that positions should come from the memory read
(`read_pos`), not from the router regressing a number out of text. n20 ignored that and
made the router predict the position, which is the wrong place for that job.

This step does ONE thing and measures ONE thing: train the action classifier alone and
check it against the spec's criterion (action exact >= 0.90 on held-out phrasings).
No position head, no memory chain -- if the action classifier cannot clear 0.90 on its
own, nothing downstream can be trusted and the rest of the fix is pointless.

Router size is also brought into the spec'd range (200K-500K) instead of n20's 1166K,
because that overfit is a plausible cause of the held-out gap and it is cheap to remove.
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
OUT = os.path.join(RUNS, "v2_n21_s1_action_only.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]     # NOOP = out of scope, must be refused


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n21/s1: action classification only, router in spec size ==")

    # ---------------- question generators, per action ----------------
    def q_read_pos(k):
        return random.choice(["第 %d 项的值是什么", "%d 号的值", "查询第 %d 项",
                             "给我第 %d 个", "第 %d 项是多少"])

    def q_read_max(k):
        return random.choice(["最大的值是多少", "最大的是哪个", "找出最大值"])

    def q_read_argmax(k):
        return random.choice(["值最大的在第几项", "哪个位置的值最大", "最大值在哪"])

    def q_read_rank(k):
        return random.choice(["第 %d 项排第几", "%d 号排名第几", "第 %d 项的名次"])

    def q_add(k):
        return random.choice(["第 %d 项加起来是多少", "把前 %d 项相加", "前 %d 项的总和"])

    def q_compare(k):
        return random.choice(["第 %d 项和第一项哪个大", "比较第 %d 项", "%d 项谁更大"])

    def q_count(k):
        return random.choice(["有几项", "总共多少个", "一共多少项"])

    def q_noop():
        return random.choice(["今天天气怎么样", "帮我写一段代码", "这个项目的进度",
                             "随便聊聊", "明天几点开会", "给我讲个故事"])

    GEN = [(0, q_read_pos), (1, q_read_max), (2, q_read_argmax), (3, q_read_rank),
           (4, q_add), (5, q_compare), (6, q_count), (7, lambda k: q_noop())]

    # held-out phrasing templates per action (never used in training)
    HELD = {
        0: ["编号 %d 对应什么", "我要第 %d 项的内容", "%d 项的值是"],
        1: ["最大值给我", "哪个值最大"],
        2: ["最大值的位置", "排在最前面的值在第几项"],
        3: ["%d 项排在什么位置", "%d 号第几名"],
        4: ["%d 项求和", "把 %d 项加一下"],
        5: ["%d 项和首项比", "%d 与第一项比较"],
        6: ["一共几个", "数量是多少"],
        7: ["闲聊一下", "解释一下人生"],
    }

    def build(n_per, use_held=False, ks=(1, 256)):
        data = []
        for lab, gen in GEN:
            for _ in range(n_per):
                k = random.randint(ks[0], ks[1])
                if use_held:
                    t = random.choice(HELD[lab])
                    q = t % k if "%d" in t else t
                else:
                    q = gen(k) if lab != 7 else q_noop()
                data.append((enc.encode(q), lab))
        random.shuffle(data)
        return data

    train = build(200)
    held = build(60, use_held=True)

    # ---------------- router: small, action head only ----------------
    class ActionRouter(nn.Module):
        def __init__(self, vocab, d=96):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.body = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                      nn.Linear(d, d), nn.GELU())
            self.head = nn.Linear(d, len(ACTIONS))
            self.d = d

        def forward(self, ids):
            x = self.emb(ids)
            mask = (ids != 0).float().unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.head(self.body(h))

    r = ActionRouter(V).cuda()
    n_r = sum(p.numel() for p in r.parameters())
    say("   router params %d (%.0fK), spec says 200-500K" % (n_r, n_r / 1e3))

    def batches(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            ch = data[i:i + bs]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, torch.tensor([c[1] for c in ch], device=dev)

    opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()
    EPOCHS = 60
    for ep in range(EPOCHS):
        r.train()
        tot = 0.0
        for ids, lab in batches(train):
            loss = ce(r(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach())
        if (ep + 1) % 20 == 0:
            say("      epoch %2d loss %.4f" % (ep + 1, tot / max(1, len(train) // 64)))

    # ---------------- evaluate ----------------
    def acc(data):
        r.eval()
        per = {}
        ok = 0
        with torch.no_grad():
            for ids, lab in batches(data, bs=128):
                pred = r(ids).argmax(-1)
                for p, l in zip(pred.tolist(), lab.tolist()):
                    per.setdefault(l, [0, 0])
                    per[l][0] += (p == l)
                    per[l][1] += 1
                    ok += (p == l)
        return ok / len(data), {ACTIONS[k]: round(v[0] / v[1], 3) for k, v in sorted(per.items())}

    tr_acc, tr_per = acc(train)
    hd_acc, hd_per = acc(held)
    say("\n   TRAIN action exact %.3f" % tr_acc)
    say("   HELD  action exact %.3f   %s" % (hd_acc, hd_per))

    # refusal specifically
    oos = [(enc.encode(q_noop()), 7) for _ in range(200)]
    ref_acc, _ = acc(oos)
    say("   refusal (NOOP) %.3f" % ref_acc)

    out = {"router_params": n_r, "train_action": round(tr_acc, 3),
           "held_action": round(hd_acc, 3), "held_per_action": hd_per,
           "refusal": round(ref_acc, 3),
           "spec_criterion": "held action >= 0.90"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    verdict = "PASS" if hd_acc >= 0.90 else "FAIL"
    say("\n   VERDICT: %s (spec needs held >= 0.90)" % verdict)
    say("DONE -> %s" % OUT)


if __name__ == "__main__":
    main()
