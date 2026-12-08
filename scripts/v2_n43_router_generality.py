"""n43: the router carries generalisation; OC stays exact. Measure the split.

The decision: do NOT try to make OC generalise. n42 measured that a zero-training read
cannot interpolate (best MAE 0.2473 with hard one-hot keys, and the softmax temperature
had no effect at all because the similarity is binary). So the division of labour is:

    ROUTER (trained)   free text -> a key, including unseen phrasings
    OC     (zero grad) key -> value, exactly

This probe tests that split on the thing that actually breaks: an unseen PHRASING of a
question whose answer IS stored. That is the realistic generalisation case -- the user
says it differently, the data has not changed.

Three routers, increasing training:

    R1  keyword router      no training; the lexical table (n28)
    R2  char-bag router     trained, 96-dim, 6 frame families per action (n23)
    R3  R2 + key slot       trained to emit BOTH the action and the ordinal

Measured on held-out phrasings, and the decisive metric is not the action but whether the
final token is right end to end. A router that picks the right action but a wrong ordinal
still produces a wrong answer, and that failure is invisible if only action accuracy is
reported.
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
OUT = os.path.join(RUNS, "v2_n43_router_generality.json")

DS = 64
N_ITEMS = 64          # stored items
N_ORDINALS = 128      # ordinal vocabulary size for the slot head


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import oc_pipeline as OC
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n43: router generalises, OC stays exact ==")

    # ---- training frames per action (the 6 that n23 measured as the sweet spot) ----
    KW = {
        0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
        1: ["最大", "最多", "最高"],
        4: ["加起来", "求和", "相加", "总和"],
        6: ["几项", "多少个", "多少项", "数量"],
    }
    TRAIN = {
        0: ["{kw}的值是什么", "{kw}的值", "查询{kw}", "给我{kw}", "{kw}是多少", "{kw}对应什么"],
        1: ["{kw}的值是多少", "找{kw}值", "{kw}给我", "哪个值{kw}", "{kw}是多少", "{kw}那个"],
        4: ["第 {k} 项{kw}是多少", "把前 {k} 项{kw}", "前 {k} 项的{kw}", "{kw}多少", "{kw}是几", "{kw}结果"],
        6: ["有{kw}", "总共{kw}", "一共{kw}", "{kw}", "{kw}多少", "统计{kw}"],
    }
    HELD = {
        0: ["{kw}是啥", "{kw}那个值呢", "{kw}的内容", "{kw}指什么", "看看{kw}"],
        1: ["{kw}那个值", "给我{kw}的", "{kw}的是哪个"],
        4: ["{kw}结果是多少", "算{kw}", "{kw}等于多少"],
        6: ["{kw}啊", "统计{kw}数量", "数一下{kw}"],
    }

    def make_q(lab, k, held=False):
        bank = HELD[lab] if held else TRAIN[lab]
        kw = random.choice(KW[lab]).replace("{k}", str(k))
        return random.choice(bank).format(kw=kw, k=k)

    def build(held=False, n_keys=200):
        data = []
        for lab in KW:
            for _ in range(n_keys):
                k = random.randint(1, N_ITEMS)
                data.append((enc.encode(make_q(lab, k, held)), lab, k))
        random.shuffle(data)
        return data

    train = build(n_keys=300)
    held = build(held=True, n_keys=60)

    # ---- R3: action-only router; the ordinal comes from DIGIT READING ----
    # The first version added a slot head and trained it, which measured 0.175 -- worse
    # than reading the digits (1.000). That is the same mistake n20 made: regressing an
    # exact quantity out of text when the text already contains it. The division that
    # works is: the router generalises the INTENT, the digit reader does the exact part.
    class ActionRouter(nn.Module):
        def __init__(self, vocab, d=96):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.body = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.act = nn.Linear(d, len(OC.ACTIONS))

        def forward(self, ids):
            x = self.emb(ids)
            mask = (ids != 0).float().unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.act(self.body(h))

    router = ActionRouter(V).cuda()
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

    for ep in range(120):
        router.train()
        for ids, lab in batches(train):
            loss = ce(router(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    say("   R3 router: %d params (action head only; ordinal is read, not regressed)" % n_par)

    # ---- OC: exact storage (unchanged) ----
    values = random.sample(range(V), N_ITEMS)
    DATA = {k: values[k - 1] for k in range(1, N_ITEMS + 1)}
    pipe = OC.OCPipeline(router=None, encode=enc.encode, device=dev)
    for k, v in DATA.items():
        pipe.write(k, v)

    def read_oc(k):
        return pipe.read(k)[0]

    # ---- three routers on held-out phrasings ----
    def eval_r1():
        """keyword router: no training, action from the lexical table.

        Denominators are per-capability, not per-item: the ordinal only exists for
        action-0 questions, so dividing ordinal hits by all 240 items produces 0.250 out
        of a perfectly correct reader (n43 measured exactly that, and n43b showed the
        reader is 60/60). Each rate below is over the items it is defined on.
        """
        act_ok = act_n = 0
        pos_ok = pos_n = 0
        for ids, lab, k in held:
            q = enc.decode(ids)
            hits = OC.lex_actions(q)
            a = next(iter(hits)) if len(hits) == 1 else None
            act_ok += (a == lab)
            act_n += 1
            if lab == 0:                       # only these need a position
                pos_n += 1
                ordv = OC.read_ordinal(q)
                if ordv is not None and ordv in DATA:
                    got = read_oc(ordv)
                    pos_ok += (got == DATA[k] and ordv == k)
        return act_ok / act_n, None, (pos_ok / pos_n if pos_n else 0.0)

    def eval_r3():
        """trained router for the ACTION, digit reading for the ordinal, OC for the value.

        Same per-capability denominators as eval_r1, so the two are comparable.
        """
        act_ok = act_n = 0
        pos_ok = pos_n = 0
        router.eval()
        with torch.no_grad():
            for ids, lab, k in held:
                t = torch.tensor([ids], dtype=torch.long, device=dev)
                a = int(router(t).argmax())
                act_ok += (a == lab)
                act_n += 1
                if lab == 0:
                    pos_n += 1
                    q = enc.decode(ids)
                    ordv = OC.read_ordinal(q)
                    if ordv is not None and ordv in DATA:
                        got = read_oc(ordv)
                        pos_ok += (got == DATA[k] and ordv == k)
        return act_ok / act_n, None, (pos_ok / pos_n if pos_n else 0.0)

    r1_act, _, r1_e2e = eval_r1()
    r3_act, _, r3_e2e = eval_r3()

    # per-capability denominators (position only defined on action-0 items)
    n_pos = sum(1 for _, lab, _ in held if lab == 0)
    say("\n-- held-out phrasings, %d items (%d of them action-0) --" % (len(held), n_pos))
    say("   %-32s act %.3f  chain-on-action0 %.3f"
        % ("R1 keyword (no training)", r1_act, r1_e2e))
    say("   %-32s act %.3f  chain-on-action0 %.3f"
        % ("R3 trained (act) + read digits", r3_act, r3_e2e))
    say("\n   NOTE: 'chain-on-action0' is over the %d action-0 items only." % n_pos)
    say("   Dividing position hits by all %d items is what produced the spurious 0.250"
        % len(held))
    say("   in the first run of this probe; n43b measured the reader itself at 60/60.")

    # ---- the split, stated as numbers ----
    say("\n== the split ==")
    say("   router contributes (generalisation): held action %.3f over %d items"
        % (r3_act, len(held)))
    say("   digit reader contributes (exact):    held chain %.3f over %d items"
        % (r3_e2e, n_pos))
    say("   OC contributes (exactness): read of a stored key is exact by construction")

    out = {"n_held": len(held), "n_action0": n_pos, "router_params": n_par,
           "R1_keyword": {"act": round(r1_act, 3), "chain_action0": round(r1_e2e, 3)},
           "R3_trained": {"act": round(r3_act, 3), "chain_action0": round(r3_e2e, 3)},
           "oc_read": "exact by construction (n18: 1.000 at N=1024)",
           "split": "router = generalise, digits = exact ordinal, OC = exact value",
           "metric_fix": "per-capability denominators; the 0.250 was a denominator bug"}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
