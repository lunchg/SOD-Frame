"""n27: lexical trigger -- ask when the question matches MORE THAN ONE action's keywords.

n26 showed why a probability margin cannot be the trigger: "哪个数字最靠前" put 0.990 on
read_max and ~0.00x on read_argmax, so no second candidate ever entered the margin. The
right reading existed but was numerically invisible.

A lexical trigger does not depend on the router's distribution at all. It asks a
different question: "how many actions does this sentence actually admit?" Words like
最/靠前 appear in both the "largest value" family and the "position of the largest"
family, so the sentence genuinely is ambiguous -- and that is exactly when a person
asks rather than picking.

    count action keyword hits
    exactly one action matched      -> answer with it
    two or more actions matched     -> ambiguous, ask
    zero matched                    -> out of scope, ask

The keyword table is small, explicit and inspectable, which is the point: when it is
wrong you can see which word caused it, unlike a 96-dim hidden state.

Measured against the same two sets as n26, so the comparison is direct:
    ambiguous set   how many are now asked
    clear set       how many are still answered without asking (false asks)
plus the router-only baseline for reference.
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
OUT = os.path.join(RUNS, "v2_n27_lexical_trigger.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]

# keyword table: which surface words admit which action.
# Deliberately overlapping -- "最" and "靠前" both admit read_max AND read_argmax, which
# is the real ambiguity in Chinese for "which is biggest / where is the biggest".
LEX = {
    0: ["第", "号", "编号", "项的值"],           # explicit ordinal reference
    1: ["最大", "最多", "最高", "最", "那个值"],
    2: ["位置", "在哪", "靠前", "第几项", "哪个位置"],
    3: ["排名", "名次", "排第", "第几", "老几"],
    4: ["加", "求和", "相加", "总和", "之和", "汇个总", "总数"],
    5: ["比较", "谁大", "哪个大", "谁更", "占上风", "谁高"],
    6: ["几项", "几个", "多少个", "多少项", "数量", "数到尾"],
}
# terms that are too generic to discriminate on their own
IGNORE = ["的", "是", "吗", "呢", "什么", "多少"]


def say(*a):
    print(*a, flush=True)


def lex_actions(q):
    """Which actions does this sentence admit, by keyword?"""
    hits = {}
    for a, kws in LEX.items():
        hit = [w for w in kws if w in q]
        if hit:
            hits[a] = hit
    return hits


def decide_lexical(q):
    hits = lex_actions(q)
    if not hits:
        return {"decision": "ask", "why": "no action keyword matched"}
    if len(hits) == 1:
        a = next(iter(hits))
        return {"decision": "answer", "action": a, "why": "keywords %s" % list(hits[a])}
    return {"decision": "ask",
            "why": "ambiguous: " + "; ".join("%s<-%s" % (ACTIONS[a], hits[a])
                                             for a in sorted(hits))}


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n27: lexical ambiguity trigger ==")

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

    def router_a(q):
        with torch.no_grad():
            logits = r(torch.tensor([enc.encode(q)], dtype=torch.long, device=dev))
            return int(logits[0].argmax())

    # ---- test sets ----
    # AMBIG: sentences where two actions are genuinely defensible
    AMBIG = [("哪个数字最靠前", 2), ("哪一项是最大的", 1), ("第几项的值最高", 2),
             ("谁站得最高", 1), ("它排老几", 3), ("最大的那个排第几", 3)]
    # CLEAR: one reading only
    CLEAR = [("总共几项", 6), ("把数据加起来是多少", 4), ("第 2 项的值是什么", 0),
             ("一共多少个", 6), ("第 3 号的排名", 3)]
    # OOS: nothing should match
    OOS = ["今天天气怎么样", "帮我写一段代码", "讲讲历史"]

    say("\n-- AMBIGUOUS: must ask --")
    asked = 0
    for q, lab in AMBIG:
        d = decide_lexical(q)
        ra = router_a(q)
        asked += (d["decision"] == "ask")
        say("   %-18s lexical=%-8s router=%-12s  %s"
            % (q, d["decision"], ACTIONS[ra], d["why"][:46]))
    say("   asked: %d/%d" % (asked, len(AMBIG)))

    say("\n-- CLEAR: must answer, not ask --")
    ok = 0
    for q, lab in CLEAR:
        d = decide_lexical(q)
        good = (d["decision"] == "answer" and d["action"] == lab)
        ok += good
        say("   %-18s lexical=%-8s %-12s %s"
            % (q, d["decision"], ("-> " + ACTIONS[d["action"]]) if d["decision"] == "answer"
               else "", d["why"][:40]))
    say("   answered correctly: %d/%d" % (ok, len(CLEAR)))

    say("\n-- OUT OF SCOPE: must ask --")
    oos_asked = sum(1 for q in OOS if decide_lexical(q)["decision"] == "ask")
    for q in OOS:
        say("   %-18s %s" % (q, decide_lexical(q)["why"][:46]))
    say("   asked: %d/%d" % (oos_asked, len(OOS)))

    out = {"ambiguous_asked": f"{asked}/{len(AMBIG)}",
           "clear_answered": f"{ok}/{len(CLEAR)}",
           "oos_asked": f"{oos_asked}/{len(OOS)}",
           "trigger": "lexical: >1 action keyword match"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   ambiguous asked     %d/%d" % (asked, len(AMBIG)))
    say("   clear answered      %d/%d (false asks %d)" % (ok, len(CLEAR), len(CLEAR) - ok))
    say("   out-of-scope asked  %d/%d" % (oos_asked, len(OOS)))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
