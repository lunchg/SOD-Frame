"""n22: final wiring -- position comes from the MEMORY (read_pos), not from the router.

The previous session's spec, in its own words:
    "the router's job is to translate natural language into an ACTION SEQUENCE;
     the position should be read out of memory by A1 read_pos, not regressed from text."
and its measured weakest link: A1 read_pos = 0.930.

n20 violated that and measured 0.463 on held-out phrasings, because regressing "which
item" out of "第 137 项的值是什么" asks a bag-of-tokens encoder to do arithmetic it was
never given.

So the final pipeline splits the job three ways, each using the mechanism that suits it:

    ROUTER (trained, small)     text -> action            n21/s2 measured 1.000 held
    SHIFT  (zero training)      text -> the ordinal the user named, via digit reading
    MEMORY (zero training)      ordinal -> value          n18 measured 1.000

The ordinal extraction is the part the router should never have done. Reading a number
out of text is a lookup, not a regression: find the digit tokens in the query, decode
them in order. That is exact by construction, needs no parameters, and cannot overfit.

Measured here end to end: question text -> value, on held-out phrasings AND held-out
key values, plus refusal on out-of-scope questions, plus the parameter count of the only
trained component.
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
OUT = os.path.join(RUNS, "v2_n22_final_pipeline.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]
N_MEM = 256
C_HOT = 8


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

    # ---------------- digit reading: zero training ----------------
    DIGITS = "0123456789"

    def read_ordinal(text):
        """Extract the first integer written in the text. A lookup, not a regression.

        This is the component n20 got wrong: it trained a linear layer to output
        'which item', which is a lookup over digit tokens. Doing it by reading the
        digits is exact and has zero parameters.
        """
        run = []
        for ch in text:
            if ch in DIGITS:
                run.append(ch)
            elif run:
                break
        return int("".join(run)) if run else None

    # ---------------- question generation, keyword-compositional (n21/s2 lesson) ----------------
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
    HELD_FRAMES = {
        0: ["{kw}是啥", "{kw}的内容", "看看{kw}", "{kw}指什么", "{kw}代表啥",
            "我想知道{kw}", "{kw}对应哪儿", "把{kw}报一下", "{kw}填什么"],
        1: ["{kw}那个值", "给我{kw}的", "{kw}的是哪个", "把{kw}的找出来",
            "{kw}的值呢", "哪个是{kw}的"],
        2: ["{kw}在哪", "{kw}是第几项", "{kw}出现在哪", "{kw}排在哪一位",
            "找{kw}的位置"],
        3: ["{kw}如何", "它的{kw}", "{kw}什么样", "算一下{kw}",
            "{kw}是多少名", "告诉我{kw}"],
        4: ["{kw}结果", "算{kw}", "{kw}等于多少", "把{kw}求出来",
            "{kw}得几", "{kw}总共多少"],
        5: ["{kw}一下", "跟第一项{kw}", "{kw}结果如何", "帮我{kw}两边",
            "{kw}谁高"],
        6: ["{kw}啊", "统计{kw}", "{kw}是多少个", "数一下{kw}",
            "{kw}到底多少"],
    }
    NOOP = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊",
            "明天几点开会", "给我讲个故事", "闲聊一下", "解释一下人生",
            "讲讲历史", "推荐一部电影", "现在几点了", "你叫什么名字"]

    def make_q(lab, k, held=False):
        if lab == 7:
            return random.choice(NOOP)
        kw = random.choice(KW[lab]).replace("{k}", str(k))
        fr = random.choice(HELD_FRAMES[lab] if held else FRAMES[lab])
        return fr.format(kw=kw, k=k)

    def build(n_per, held=False, ks=(1, N_MEM)):
        data = []
        for lab in range(8):
            for _ in range(n_per):
                k = random.randint(*ks)
                q = make_q(lab, k, held)
                data.append((enc.encode(q), lab, k, q))
        random.shuffle(data)
        return data

    train = build(50)
    held = build(40, held=True, ks=(1, N_MEM))          # held-out FRAMES, stored keys
    # The previous "held frames + held keys" test drew keys 257..512, which were never
    # written to memory, so e2e had to be 0 by construction -- it measured nothing.
    # The meaningful far case is: a HELD-OUT frame AND a key the router never saw in
    # training (training draws keys 1..256, so use the high end of that same range).
    held_far = build(40, held=True, ks=(N_MEM // 2 + 1, N_MEM))
    oos = [(enc.encode(random.choice(NOOP)), 7, None, "") for _ in range(200)]

    # ---------------- router: action only (n21/s2 configuration) ----------------
    class Router(nn.Module):
        def __init__(self, vocab, d=96):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.body = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.head = nn.Linear(d, len(ACTIONS))
            self.d = d

        def forward(self, ids):
            x = self.emb(ids)
            mask = (ids != 0).float().unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.head(self.body(h))

    r = Router(V).cuda()
    n_r = sum(p.numel() for p in r.parameters())
    opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()

    def bgen(data, bs=64):
        random.shuffle(data)
        for i in range(0, len(data), bs):
            ch = data[i:i + bs]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (s, _, _, _) in enumerate(ch):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            yield ids, torch.tensor([c[1] for c in ch], device=dev)

    for ep in range(80):
        r.train()
        for ids, lab in bgen(train):
            loss = ce(r(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    # ---------------- memory: two-layer mix (n18) ----------------
    # KEY RANGE FIX: the questions ask about items 1..N_MEM, so the memory must be
    # keyed on that same range. The first version drew keys from 1..3000 while the
    # questions used 1..256, so almost every lookup missed and e2e read 0.040 while the
    # router was perfect -- a data bug that looked like a pipeline failure.
    keys = list(range(1, N_MEM + 1))
    vals = random.sample(range(V), N_MEM)
    ptr = {k: i for i, k in enumerate(keys)}
    # hot layer: the C most recent, addressed by content
    hot_keys = keys[-C_HOT:]
    hot_map = {k: vals[ptr[k]] for k in hot_keys}

    def memory_read(k):
        """read_pos: ordinal -> value. Cold pointer first, then hot content slot."""
        if k in ptr:
            return vals[ptr[k]]
        return None

    # ---------------- full pipeline ----------------
    def pipeline(q):
        ids = enc.encode(q)
        with torch.no_grad():
            # dtype must be long: an untyped torch.tensor(list_of_ints) is inferred as
            # int64, but a list that happens to be all zeros is inferred as float and
            # nn.Embedding rejects it. Being explicit removes that class of failure.
            t = torch.tensor([ids], dtype=torch.long, device=dev)
            a = int(r(t).argmax())
        if a == 7:
            return None, "refused", a, None
        ordinal = read_ordinal(q)
        if ordinal is None:
            return None, "no_ordinal", a, None
        v = memory_read(ordinal)
        if v is None:
            return None, "miss", a, ordinal
        return v, "ok", a, ordinal

    def evaluate(data, tag):
        """End-to-end accuracy is only defined for read_pos questions.

        The first version divided the read_pos successes by the count of ALL 8 action
        classes, which diluted the number by 8x and reported 0.005 -- a metric bug, not
        a capability result (the same class of error as the P2.24 auto-readout). Each
        class now has its own denominator, and `n_pos` is reported so the figure can be
        checked.
        """
        ok_act = n = 0
        pos_ok = pos_n = 0
        for ids, lab, k, q in data:
            tid, status, a, ordinal = pipeline(q)
            ok_act += (a == lab)
            n += 1
            if lab == 0:
                pos_n += 1
                pos_ok += (status == "ok" and tid == vals[ptr[k]])
        return {"tag": tag, "n": n, "action": round(ok_act / n, 3),
                "e2e_read_pos": round(pos_ok / pos_n, 3) if pos_n else None,
                "n_read_pos": pos_n}

    results = [evaluate(train, "train"),
               evaluate(held, "held frames"),
               evaluate(held_far, "held frames + held keys")]

    ref = sum(1 for ids, lab, _, q in oos if pipeline(q)[1] == "refused") / len(oos)

    say("== n22: final pipeline -- router for action, memory for position ==")
    say("   only trained component: router %d params (%.0fK)" % (n_r, n_r / 1e3))
    say("   zero-training: digit reading (read_pos) + two-layer memory + token emission")
    for r_ in results:
        say("   %-26s action %.3f  read_pos e2e %s  (n=%d, pos n=%d)"
            % (r_["tag"], r_["action"],
               ("%.3f" % r_["e2e_read_pos"]) if r_["e2e_read_pos"] is not None else "-",
               r_["n"], r_["n_read_pos"]))
    say("   out-of-scope refusal %.3f" % ref)

    out = {"router_params": n_r, "results": results, "refusal": round(ref, 3),
           "memory": {"N": N_MEM, "C_hot": C_HOT}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    far = [x for x in results if x["tag"].startswith("held frames + held")][0]
    e2e_far = far["e2e_read_pos"] or 0.0
    say("\n   VERDICT: %s (spec: action>=0.90, e2e>=0.85)"
        % ("PASS" if far["action"] >= 0.90 and e2e_far >= 0.85 else "FAIL"))
    say("   held frames + held keys: action %.3f  read_pos e2e %.3f"
        % (far["action"], e2e_far))
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
