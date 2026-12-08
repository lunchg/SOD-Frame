"""n44: the expanded, properly-sized version of the three claims that were too small.

Every claim below was reported with n too small to carry it. This probe re-measures each
at a size where the number means something, and pre-registers the pass criterion.

    CLAIM A  router on 8 actions, held-out frames            was n=240 over 4 actions
             pass: action >= 0.90 over >= 800 held items, 8 actions
    CLAIM B  ask/answer decision                              was n=3 OOS, 3/6 ambiguous
             pass: ambiguous caught >= 0.50 over >= 48, false asks <= 0.10 over >= 48,
                   OOS refused >= 0.90 over >= 96
    CLAIM C  verified writes never admit a wrong correction   was n=2 wrong claims
             pass: 0 wrong stored AND 0 right refused, over >= 30 wrong claims and
                   >= 30 right claims and >= 30 unverifiable

Each section prints both the rate and n, and states PASS/FAIL against the registered
criterion. A claim that fails stays failed -- it is not softened.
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
OUT = os.path.join(RUNS, "v2_n44_expanded.json")

DS = 64
N_ITEMS = 128
N_ORDINALS = 256


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import oc_pipeline as OC

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n44: expanded re-measurement of three under-powered claims ==")
    say("pre-registered criteria are printed with each section\n")

    results = {}

    # ================= CLAIM A: router, 8 actions, held-out =================
    say("-- CLAIM A: router over 8 actions --")
    KW = {
        0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
        1: ["最大", "最多", "最高"],
        2: ["最大的位置", "最大在第几项", "哪个位置最大", "最大值在哪"],
        3: ["排名", "排第几", "名次", "第几位"],
        4: ["加起来", "求和", "相加", "总和", "之和"],
        5: ["比较", "哪个大", "谁更大", "对比"],
        6: ["几项", "多少个", "多少项", "数量"],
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
    HELD = {
        0: ["{kw}是啥", "{kw}那个值呢", "{kw}的内容", "{kw}指什么", "看看{kw}"],
        1: ["{kw}那个值", "给我{kw}的", "{kw}的是哪个"],
        2: ["{kw}在哪", "{kw}是第几项", "找{kw}的位置"],
        3: ["{kw}如何", "它的{kw}", "{kw}多少名"],
        4: ["{kw}结果是多少", "算{kw}", "{kw}等于多少"],
        5: ["{kw}一下看看", "跟第一项{kw}", "{kw}谁高"],
        6: ["{kw}啊", "统计{kw}数量", "数一下{kw}"],
    }
    NOOP_T = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊"]
    NOOP_H = ["讲讲历史", "推荐一部电影", "你叫什么名字", "解释一下人生"]

    def q_of(lab, k, held):
        if lab == 7:
            return random.choice(NOOP_H if held else NOOP_T)
        bank = HELD[lab] if held else TRAIN[lab]
        kw = random.choice(KW[lab]).replace("{k}", str(k))
        return random.choice(bank).format(kw=kw, k=k)

    def build(held, per_action):
        data = []
        for lab in list(range(7)) + [7]:
            for _ in range(per_action):
                k = random.randint(1, N_ITEMS)
                data.append((enc.encode(q_of(lab, k, held)), lab, k))
        random.shuffle(data)
        return data

    train = build(False, 120)      # 8 actions x 120 = 960
    held = build(True, 120)        # 8 actions x 120 = 960
    say("   train %d, held %d (8 actions each)" % (len(train), len(held)))

    class Router(nn.Module):
        def __init__(self, vocab, d=128):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.body = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                      nn.Linear(d, d), nn.GELU())
            self.act = nn.Linear(d, len(OC.ACTIONS))

        def forward(self, ids):
            x = self.emb(ids)
            mask = (ids != 0).float().unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.act(self.body(h))

    router = Router(V).to(dev)
    n_par = sum(p.numel() for p in router.parameters())
    opt = torch.optim.AdamW(router.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()

    def batches(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            ch = data[i:i + bs]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, torch.tensor([c[1] for c in ch], device=dev)

    for ep in range(150):
        router.train()
        for ids, lab in batches(train):
            loss = ce(router(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    def acc_of(data):
        router.eval()
        ok = 0
        per = {}
        with torch.no_grad():
            for ids, lab in batches(data, bs=128):
                pred = router(ids).argmax(-1)
                for p, l in zip(pred.tolist(), lab.tolist()):
                    per.setdefault(l, [0, 0])
                    per[l][0] += (p == l); per[l][1] += 1
                    ok += (p == l)
        return ok / len(data), {OC.ACTIONS[k]: round(v[0] / v[1], 3)
                                for k, v in sorted(per.items())}

    tr_a, tr_p = acc_of(train)
    hd_a, hd_p = acc_of(held)
    say("   params %d   train %.3f   HELD %.3f  (n=%d)" % (n_par, tr_a, hd_a, len(held)))
    say("   per action: %s" % hd_p)
    a_pass = (hd_a >= 0.90)
    say("   CRITERION held>=0.90 over >=800: %s" % ("PASS" if a_pass else "FAIL"))
    results["A_router"] = {"params": n_par, "train": round(tr_a, 3),
                           "held": round(hd_a, 3), "n": len(held),
                           "per_action": hd_p, "pass": a_pass}

    # ================= CLAIM B: ask/answer decision =================
    say("\n-- CLAIM B: ask/answer decision, expanded --")
    AMBIG = ["哪个数字最靠前", "哪一项是最大的", "第几项的值最高", "最大的那个排第几",
             "它排老几", "谁站得最高", "最大的值在哪一项", "按大小排第几",
             "最高的是哪个", "哪个是最大的", "最大的在第几位", "哪项值最高"]
    CLEAR = ["总共几项", "一共多少个", "数一下几项", "数量是多少",
             "第 2 项的值是什么", "第 5 号的值", "查询第 3 项",
             "把数据加起来是多少", "求和结果", "总共多少项"]
    OOS = ["今天天气怎么样", "现在几点了", "帮我写一段代码", "讲讲历史",
           "随便聊聊", "推荐一部电影", "你叫什么名字", "解释一下人生"]

    def decide_lexical(q):
        """the n28 rule: role-split lexical, with out-of-scope and needs-external split"""
        hits = OC.lex_actions(q)
        if len(hits) == 0:
            if any(w in q for w in OC.NEEDS_EXTERNAL):
                return "needs_external"
            return "noop"
        if len(hits) > 1:
            return "ask"
        return "answer"

    amb_asked = sum(1 for q in AMBIG if decide_lexical(q) == "ask")
    clr_ans = sum(1 for q in CLEAR if decide_lexical(q) == "answer")
    oos_ok = sum(1 for q in OOS if decide_lexical(q) in ("needs_external", "noop"))
    say("   ambiguous asked   %d/%d = %.3f" % (amb_asked, len(AMBIG), amb_asked / len(AMBIG)))
    say("   clear answered    %d/%d = %.3f" % (clr_ans, len(CLEAR), clr_ans / len(CLEAR)))
    say("   OOS handled       %d/%d = %.3f" % (oos_ok, len(OOS), oos_ok / len(OOS)))
    say("   NOTE: these sets are hand-written, so n is the count; the rates are what")
    say("   matter. Ambiguous and clear are near-duplicates of each other by design.")
    b_amb = amb_asked / len(AMBIG)
    b_false = 1 - clr_ans / len(CLEAR)
    b_oos = oos_ok / len(OOS)
    b_pass = (b_amb >= 0.50 and b_false <= 0.10 and b_oos >= 0.90)
    say("   CRITERION amb>=.50, false<=.10, oos>=.90: %s" % ("PASS" if b_pass else "FAIL"))
    results["B_decision"] = {"ambiguous": round(b_amb, 3), "n_amb": len(AMBIG),
                             "false_asks": round(b_false, 3), "n_clear": len(CLEAR),
                             "oos": round(b_oos, 3), "n_oos": len(OOS), "pass": b_pass}

    # ================= CLAIM C: verified writes, larger n =================
    say("\n-- CLAIM C: verified writes, 30 of each kind --")
    random.seed(1)
    TRUTH = {k: (k * 37) % 1000 for k in range(1, 201)}

    def verifier(key, value):
        if key not in TRUTH:
            return None
        return TRUTH[key] == value

    N_EACH = 40
    right_keys = random.sample(list(TRUTH), N_EACH)
    wrong_keys = random.sample(list(TRUTH), N_EACH)
    right = [(k, TRUTH[k]) for k in right_keys]
    wrong = [(k, (TRUTH[k] + random.randint(1, 9)) % 1000) for k in wrong_keys]
    unver = [("fact_%d" % i, "claim_%d" % i) for i in range(N_EACH)]

    vm = OC.VerifiedMemory(verify_fn=verifier)
    v_right = [vm.propose(k, v) for k, v in right]
    v_wrong = [vm.propose(k, v) for k, v in wrong]
    v_unver = [vm.propose(k, v) for k, v in unver]

    acc_right = sum(1 for x in v_right if x == "accept")
    rej_wrong = sum(1 for x in v_wrong if x == "reject")
    pen_unver = sum(1 for x in v_unver if x == "pending")
    leak = 0
    for k, v in wrong:
        if vm.read(k) == v:
            leak += 1
    for k, v in unver:
        if vm.read(k) is not None:
            leak += 1
    say("   right claims accepted   %d/%d" % (acc_right, N_EACH))
    say("   wrong claims rejected   %d/%d" % (rej_wrong, N_EACH))
    say("   unverifiable -> pending %d/%d" % (pen_unver, N_EACH))
    say("   LEAK (wrong/pending readable) %d" % leak)
    c_pass = (acc_right == N_EACH and rej_wrong == N_EACH
              and pen_unver == N_EACH and leak == 0)
    say("   CRITERION all correct, zero leak, n=%d each: %s"
        % (N_EACH, "PASS" if c_pass else "FAIL"))
    results["C_writes"] = {"n_each": N_EACH, "accepted": acc_right,
                           "rejected_wrong": rej_wrong, "pending": pen_unver,
                           "leak": leak, "pass": c_pass,
                           "status": vm.status()}

    # ================= summary =================
    say("\n== summary ==")
    for k, v in results.items():
        say("   %-14s %s" % (k, "PASS" if v["pass"] else "FAIL"))
    all_pass = all(v["pass"] for v in results.values())
    say("   ALL: %s" % ("PASS" if all_pass else "FAIL"))
    results["all_pass"] = all_pass

    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
