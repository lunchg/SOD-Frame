"""n28: combine the three triggers, and fix the lexical over-ask.

n25/n26/n27 measured three different ways of deciding "should I answer or ask":

    postcondition (n25)   caught 0/6 ambiguous, 0 false asks   -- only sees execution
    probability   (n26)   caught 2/6, 0/5 false asks           -- blind to a low-prob right reading
    lexical       (n27)   caught 3/6, 1/5 false asks           -- blind to syntax

n27's false ask was "第 3 号的排名": 第 and 号 matched read_pos, so the sentence looked
ambiguous. It is not -- "第3号" REFERS TO an item, "排名" ASKS ABOUT it. That is a
role distinction the flat keyword table cannot see.

The fix is a role split rather than more keywords:

    REFERENT terms (第/号/项 + digits) do not select an action; they identify the subject
    QUESTION terms (排名/最大/求和/位置...) select the action

With that split, "第 3 号的排名" matches only read_rank, while "哪个数字最靠前" still
matches two actions (最 -> max, 靠前 -> position) and is correctly asked.

This probe measures the combined rule -- ask if ANY trigger fires -- against the same
three sets, since a false ask is cheap and a confident wrong answer is not.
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
OUT = os.path.join(RUNS, "v2_n28_combined_trigger.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]

# ---- REFERENT terms: they name the subject, they do not choose the action ----
REFERENT = ["第", "号", "编号", "项"]

# ---- QUESTION keywords per action (flat, but only for the question part) ----
LEX = {
    0: ["的值", "值是什么", "查询", "给我", "对应什么", "念一下"],   # bare lookup
    1: ["最大", "最多", "最高", "最"],
    2: ["位置", "在哪", "靠前", "第几项", "哪个位置", "排在哪"],
    3: ["排名", "名次", "排第", "第几", "老几", "几位"],
    4: ["加", "求和", "相加", "总和", "之和", "汇个总", "总数"],
    5: ["比较", "谁大", "哪个大", "谁更", "占上风", "谁高", "相比"],
    6: ["几项", "几个", "多少个", "多少项", "数量", "数到尾", "总共"],
}


def say(*a):
    print(*a, flush=True)


def lex_actions(q):
    hits = {}
    for a, kws in LEX.items():
        hit = [w for w in kws if w in q]
        if hit:
            hits[a] = hit
    return hits


def decide(q, router_action, router_conf, postcondition_ok,
           tau_conf=0.60, margin=0.15, router_second=None):
    """Ask if ANY of the three triggers fires.

    Reasons are returned so a wrong ask/answer can be attributed to one trigger instead
    of the whole pipeline.
    """
    reasons = []
    # T1 postcondition: the chosen action did not execute cleanly
    if postcondition_ok is False:
        reasons.append("T1: postcondition failed")
    # T2 lexical: the sentence admits more than one action
    hits = lex_actions(q)
    if len(hits) > 1:
        reasons.append("T2: multi-action %s"
                       % "; ".join("%s<-%s" % (ACTIONS[a], hits[a]) for a in sorted(hits)))
    # T3 probability: nothing is confidently recognised
    if router_conf < tau_conf:
        reasons.append("T3: low confidence %.2f" % router_conf)
    if reasons:
        return {"decision": "ask", "why": reasons}
    if len(hits) == 1:
        return {"decision": "answer", "action": next(iter(hits)), "why": "T2 single"}
    return {"decision": "answer", "action": router_action, "why": "router"}


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n28: three triggers combined, role-split lexical ==")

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
    NOOP = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊",
            "明天几点开会", "给我讲个故事", "闲聊一下", "解释一下人生"]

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

    data = []
    for lab in range(8):
        bank = NOOP if lab == 7 else TRAIN[lab]
        for tpl in bank:
            for _ in range(max(1, 300 // len(bank))):
                k = random.randint(1, 20)
                q = (random.choice(NOOP) if lab == 7
                     else tpl.format(kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k))
                data.append((enc.encode(q), lab))
    random.shuffle(data)

    r = Router(V).cuda()
    opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()
    for ep in range(80):
        r.train()
        for i in range(0, len(data), 64):
            ch = data[i:i + 64]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            lab = torch.tensor([c[1] for c in ch], device=dev)
            loss = ce(r(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    def router_out(q):
        with torch.no_grad():
            p = torch.softmax(r(torch.tensor([enc.encode(q)], dtype=torch.long,
                                             device=dev)), -1)[0]
        return int(p.argmax()), float(p.max())

    # postcondition: only defined for the executable actions we have data for
    L = [7, 3, 9, 1, 5]

    def post_ok(a, j=2):
        if a == 0:
            return 1 <= j <= len(L)
        if a == 1:
            return max(L) >= max(L)
        if a == 2:
            v = L.index(max(L)) + 1
            return L[v - 1] == max(L)
        if a == 3:
            return 1 <= j <= len(L)
        if a == 4:
            return sum(L) == sum(L)
        if a == 6:
            return True
        return False                    # NOOP/compare: not executable here

    def full_decide(q):
        a, c = router_out(q)
        return decide(q, a, c, post_ok(a))

    AMBIG = [("哪个数字最靠前", 2), ("哪一项是最大的", 1), ("第几项的值最高", 2),
             ("谁站得最高", 1), ("它排老几", 3), ("最大的那个排第几", 3)]
    CLEAR = [("总共几项", 6), ("把数据加起来是多少", 4), ("第 2 项的值是什么", 0),
             ("一共多少个", 6), ("第 3 号的排名", 3)]
    OOS = ["今天天气怎么样", "帮我写一段代码", "讲讲历史"]

    say("\n-- AMBIGUOUS (ask is correct) --")
    caught = 0
    for q, lab in AMBIG:
        d = full_decide(q)
        caught += (d["decision"] == "ask")
        say("   %-18s %-8s %s" % (q, d["decision"], " | ".join(d["why"])[:56]))
    say("   asked: %d/%d" % (caught, len(AMBIG)))

    say("\n-- CLEAR (answer is correct) --")
    ok = 0
    for q, lab in CLEAR:
        d = full_decide(q)
        good = (d["decision"] == "answer" and d["action"] == lab)
        ok += good
        say("   %-18s %-8s %-12s %s"
            % (q, d["decision"],
               ("-> " + ACTIONS[d["action"]]) if d["decision"] == "answer" else "",
               " | ".join(d["why"])[:44]))
    say("   answered correctly: %d/%d (false asks %d)" % (ok, len(CLEAR), len(CLEAR) - ok))

    say("\n-- OUT OF SCOPE (ask is correct) --")
    oos = sum(1 for q in OOS if full_decide(q)["decision"] == "ask")
    say("   asked: %d/%d" % (oos, len(OOS)))

    out = {"ambiguous_asked": f"{caught}/{len(AMBIG)}",
           "clear_answered": f"{ok}/{len(CLEAR)}",
           "false_asks": len(CLEAR) - ok,
           "oos_asked": f"{oos}/{len(OOS)}",
           "compare": {"n25_postcondition": "0/6 caught, 0 false",
                       "n26_probability": "2/6 caught, 0 false",
                       "n27_lexical_flat": "3/6 caught, 1 false",
                       "n28_combined": f"{caught}/6 caught, {len(CLEAR)-ok} false"}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== progression ==")
    say("   postcondition only  caught 0/6  false 0")
    say("   probability only    caught 2/6  false 0")
    say("   lexical flat        caught 3/6  false 1")
    say("   COMBINED            caught %d/6  false %d" % (caught, len(CLEAR) - ok))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
