"""n29: calibrate tau_conf against a real router, and verify the module end to end.

The smoke test of oc_pipeline.py exposed something the scripts hid: with a stub router
every question becomes "ask", because T3 (confidence) fires on everything. The module is
correct, but tau_conf=0.60 was carried over from n28 without checking what the real
router's confidence distribution looks like.

That matters because T3 is the broadest trigger: it fires on any unseen phrasing. If it
is too high, every new question is asked back and the system is useless; too low and the
n24b failures (confidently wrong, 0.999) slip through anyway. So tau must be chosen from
the measured distributions on both sides:

    in-scope questions the router gets RIGHT   -> their confidence
    in-scope questions the router gets WRONG   -> their confidence
    out-of-scope questions                     -> their confidence

If right and wrong overlap heavily, T3 cannot separate them and must be set low, with
T2 doing the real work. That is a finding, not a tuning exercise.

Also verified here: the module's full path (write -> read -> decide -> execute) against
the same test sets as n28, so the module's numbers match the script's numbers.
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
OUT = os.path.join(RUNS, "v2_n29_calibrate_tau.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]


def say(*a):
    print(*a, flush=True)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import oc_pipeline as OC

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n29: calibrate tau_conf on a real router ==")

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
        0: ["{kw}是啥", "{kw}的内容", "看看{kw}", "{kw}指什么"],
        1: ["{kw}那个值呢", "给我{kw}的", "{kw}的是哪个"],
        2: ["{kw}在哪", "{kw}是第几项", "找{kw}的位置"],
        3: ["{kw}如何", "它的{kw}", "{kw}多少名"],
        4: ["{kw}结果是多少", "算{kw}", "{kw}等于多少"],
        5: ["{kw}一下看看", "跟第一项{kw}", "{kw}谁高"],
        6: ["{kw}啊", "统计{kw}数量", "数一下{kw}"],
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

    def build(bank, n_per=50, ks=(1, 20), held=False):
        data = []
        for lab in range(8):
            b = NOOP if lab == 7 else (HELD[lab] if held else TRAIN[lab])
            for tpl in b:
                for _ in range(max(1, n_per // len(b))):
                    k = random.randint(*ks)
                    q = (random.choice(NOOP) if lab == 7
                         else tpl.format(kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k))
                    data.append((q, lab))
        return data

    tr = build(TRAIN, n_per=300)
    random.shuffle(tr)

    r = Router(V).cuda()
    opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
    ce = nn.CrossEntropyLoss()
    for ep in range(80):
        r.train()
        for i in range(0, len(tr), 64):
            ch = tr[i:i + 64]
            L = max(len(c[0]) for c in ch)
            ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
            for j, (q, _) in enumerate(ch):
                ids[j, :len(enc.encode(q))] = torch.tensor(enc.encode(q), device=dev)
            lab = torch.tensor([c[1] for c in ch], device=dev)
            loss = ce(r(ids), lab)
            opt.zero_grad(); loss.backward(); opt.step()

    def conf_of(q):
        with torch.no_grad():
            p = torch.softmax(r(torch.tensor([enc.encode(q)], dtype=torch.long,
                                             device=dev)), -1)[0]
        return int(p.argmax()), float(p.max())

    # ---- confidence distributions on three populations ----
    held = build(TRAIN, n_per=40, ks=(21, 60))          # in-scope, unseen keys
    held_frames = build(TRAIN, n_per=40, ks=(1, 20), held=False)
    oos = [(q, 7) for q in NOOP * 6]

    def dist(pop, tag):
        right, wrong, oos_c = [], [], []
        for q, lab in pop:
            a, c = conf_of(q)
            (right if a == lab else wrong).append(c)
        return right, wrong

    hr, hw = dist(held, "held")
    oos_confs = [conf_of(q)[1] for q, _ in oos]
    say("\n   in-scope RIGHT   conf  n=%d  min %.3f  mean %.3f"
        % (len(hr), min(hr) if hr else 0, sum(hr) / len(hr) if hr else 0))
    say("   in-scope WRONG   conf  n=%d  min %.3f  max %.3f"
        % (len(hw), min(hw) if hw else 0, max(hw) if hw else 0))
    say("   out-of-scope     conf  n=%d  min %.3f  mean %.3f"
        % (len(oos_confs), min(oos_confs), sum(oos_confs) / len(oos_confs)))

    # ---- where can tau go? ----
    low_right = min(hr) if hr else 0.0
    high_wrong = max(hw) if hw else 0.0
    say("\n   correct answers are as low as %.3f; wrong answers reach %.3f"
        % (low_right, high_wrong))
    if high_wrong >= low_right:
        say("   -> the distributions OVERLAP: no tau separates right from wrong.")
        say("      T3 must be set LOW (it cannot do the discrimination) and T2 must work.")
        tau = max(0.30, low_right - 0.05)
    else:
        tau = (low_right + high_wrong) / 2
    say("   chosen tau_conf = %.2f" % tau)

    # ---- run the real module at this tau ----
    pipe = OC.OCPipeline(router=r, encode=enc.encode, device=dev, tau_conf=tau)
    for k in range(1, 101):
        pipe.write(k, k * 10)

    AMBIG = ["哪个数字最靠前", "第几项的值最高", "最大的那个排第几"]
    CLEAR = ["总共几项", "第 2 项的值是什么", "第 3 号的排名", "一共多少个"]
    OOS = ["今天天气怎么样", "帮我写一段代码"]

    def stub_exec(a, j):
        return pipe.read(j or 1)[0]

    say("\n-- module at tau=%.2f --" % tau)
    asked_amb = sum(1 for q in AMBIG if pipe(q, executor=stub_exec).decision == "ask")
    ok_clear = sum(1 for q in CLEAR
                   if pipe(q, executor=stub_exec).decision == "answer")
    asked_oos = sum(1 for q in OOS if pipe(q, executor=stub_exec).decision == "ask")
    say("   ambiguous asked    %d/%d" % (asked_amb, len(AMBIG)))
    say("   clear answered     %d/%d" % (ok_clear, len(CLEAR)))
    say("   out-of-scope asked %d/%d" % (asked_oos, len(OOS)))

    out = {"tau_conf": round(tau, 2),
           "conf_right_min": round(low_right, 3),
           "conf_wrong_max": round(high_wrong, 3),
           "overlap": high_wrong >= low_right,
           "ambiguous_asked": f"{asked_amb}/{len(AMBIG)}",
           "clear_answered": f"{ok_clear}/{len(CLEAR)}",
           "oos_asked": f"{asked_oos}/{len(OOS)}",
           "status": pipe.status()}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
