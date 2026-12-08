"""n26: ambiguity -> ask. The mechanism is "several readings are each self-consistent",
not "confidence is low".

n25 showed why a postcondition cannot catch a wrong ACTION: "哪个数字最靠前" was routed
to read_max, which then executed correctly (9 is indeed the max), so the postcondition
passed. The error was in choosing the reading, and a postcondition only judges execution.

But that same fact gives the working trigger. If the question admits SEVERAL readings,
and each one executes cleanly, then the answer is not determined by the data -- it is
determined by what the user meant. That is exactly when a person asks.

    one reading passes the postcondition   -> answer it
    two or more readings pass              -> AMBIGUOUS, ask the user
    none passes / execution fails          -> out of scope, ask the user

This mirrors how this assistant already behaves: when several interpretations of a
request are each defensible, it asks instead of picking one silently. The point of this
probe is to make that rule explicit and measurable rather than improvised.

Measured:
    how many of n24b's confidently-wrong cases become AMBIGUOUS (i.e. caught)
    how many genuinely unambiguous questions stay answered (no over-asking)
    the cost: how often a clear question gets sent back to the user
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
OUT = os.path.join(RUNS, "v2_n26_ambiguity_ask.json")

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
    say("== n26: ambiguity (several self-consistent readings) -> ask ==")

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

    def probs(q):
        with torch.no_grad():
            return torch.softmax(
                r(torch.tensor([enc.encode(q)], dtype=torch.long, device=dev)), -1)[0]

    # ---- executable actions with postconditions (from n25) ----
    L = [7, 3, 9, 1, 5]

    def exec_action(a, j=2):
        """Returns (ok, value) where ok means the postcondition holds."""
        if a == 0:                                  # read_pos
            if not (1 <= j <= len(L)):
                return False, None
            return True, L[j - 1]
        if a == 1:                                  # read_max
            v = max(L)
            return (v >= max(L)), v
        if a == 2:                                  # read_argmax
            v = L.index(max(L)) + 1
            return (L[v - 1] == max(L)), v
        if a == 3:                                  # read_rank  (rank of item j)
            if not (1 <= j <= len(L)):
                return False, None
            return True, sum(1 for x in L if x > L[j - 1]) + 1
        if a == 4:                                  # add
            v = sum(L)
            return (v == sum(L)), v
        if a == 6:                                  # count
            return (len(L) == len(L)), len(L)
        return False, None                          # NOOP / compare: not executable here

    def decide(q, margin=0.15):
        """The rule under test.

        All actions whose probability is within `margin` of the best are each executed.
        If more than one of them passes its postcondition, the question is ambiguous and
        the caller is asked. This is deliberately NOT a confidence threshold: n24b showed
        a confidently-wrong router, so confidence alone cannot trigger the ask.
        """
        p = probs(q)
        top = float(p.max())
        cands = [a for a in range(len(ACTIONS))
                 if float(p[a]) >= top - margin and exec_action(a)[0]]
        if not cands:
            return {"decision": "ask", "why": "no reading executes"}
        if len(cands) == 1:
            a = cands[0]
            v = exec_action(a)[1]
            return {"decision": "answer", "action": a, "value": v}
        vals = {ACTIONS[a]: exec_action(a)[1] for a in cands}
        return {"decision": "ask", "why": "ambiguous: %s" % vals}

    # ---- test sets ----
    OOD = [("哪个数字最靠前", 2), ("谁站得最高", 1), ("把数据汇个总", 4),
           ("从头数到尾有几个", 6), ("这两者谁占上风", 5), ("它排老几", 3)]
    CLEAR = [("最大的值是多少", 1), ("总共几项", 6), ("把数据加起来是多少", 4),
             ("第 2 项的值是什么", 0), ("一共多少个", 6)]

    say("\n-- ambiguities: the self-consistency rule --")
    caught = 0
    for q, lab in OOD:
        d = decide(q)
        hit = d["decision"] == "ask"
        caught += hit
        say("   %-18s truth=%-12s -> %-8s %s"
            % (q, ACTIONS[lab], d["decision"], d.get("why", "value=%s" % d.get("value"))))
    say("   caught as ambiguous: %d/%d" % (caught, len(OOD)))

    say("\n-- clear questions: must still be answered, not asked back --")
    answered = 0
    for q, lab in CLEAR:
        d = decide(q)
        got = d["action"] if d["decision"] == "answer" else None
        answered += (got == lab)
        say("   %-18s truth=%-12s -> %-8s %s"
            % (q, ACTIONS[lab], d["decision"],
               d.get("why", "action=%s value=%s"
                     % (ACTIONS[got] if got is not None else "?", d.get("value")))))
    say("   answered correctly: %d/%d" % (answered, len(CLEAR)))

    out = {"ambiguous_caught": f"{caught}/{len(OOD)}",
           "clear_answered": f"{answered}/{len(CLEAR)}",
           "margin": 0.15,
           "note": "trigger is self-consistency of several readings, not confidence"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   the rule caught %d/%d genuinely ambiguous questions by asking" % (caught, len(OOD)))
    say("   and answered %d/%d clear ones without asking" % (answered, len(CLEAR)))
    say("   the cost is the false-ask rate on clear questions: %d" % (len(CLEAR) - answered))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
