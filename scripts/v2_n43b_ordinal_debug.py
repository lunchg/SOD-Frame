"""n43b: why is the ordinal only 0.250? Instrument, do not guess.

The e2e equals the slot number exactly (both 0.250), so the action step is not the
problem -- the ordinal extraction is. Two candidates:

    (a) some held templates contain no digit at all, so read_ordinal returns None
    (b) read_ordinal takes the FIRST digit run, which can be the wrong number when the
        template puts another number before the ordinal

This probe prints the failures instead of inferring them, and separates the two causes.
"""
import io
import json
import os
import random
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n43b_ordinal_debug.json")

DS = 64
N_ITEMS = 64


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc
    import oc_pipeline as OC

    enc = oc_enc.OCEncoder()
    say("== n43b: why is the ordinal 0.250? ==")

    KW = {
        0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
        1: ["最大", "最多", "最高"],
        4: ["加起来", "求和", "相加", "总和"],
        6: ["几项", "多少个", "多少项", "数量"],
    }
    HELD = {
        0: ["{kw}是啥", "{kw}那个值呢", "{kw}的内容", "{kw}指什么", "看看{kw}"],
        1: ["{kw}那个值", "给我{kw}的", "{kw}的是哪个"],
        4: ["{kw}结果是多少", "算{kw}", "{kw}等于多少"],
        6: ["{kw}啊", "统计{kw}数量", "数一下{kw}"],
    }

    # only action 0 (read_pos) needs an ordinal; the others do not
    rows = []
    n_need = n_none = n_wrong = n_ok = 0
    for lab in HELD:
        for tpl in HELD[lab]:
            for _ in range(12):
                k = random.randint(1, N_ITEMS)
                kw = random.choice(KW[lab]).replace("{k}", str(k))
                q = tpl.format(kw=kw, k=k)
                ordv = OC.read_ordinal(q)
                needs = (lab == 0)
                if needs:
                    n_need += 1
                    if ordv is None:
                        n_none += 1
                    elif ordv != k:
                        n_wrong += 1
                    else:
                        n_ok += 1
                rows.append({"lab": lab, "q": q, "k": k, "ord": ordv, "needs": needs})

    say("\n   action-0 items (need an ordinal): %d" % n_need)
    say("      extracted correctly : %d (%.3f)" % (n_ok, n_ok / max(1, n_need)))
    say("      no digit found      : %d (%.3f)" % (n_none, n_none / max(1, n_need)))
    say("      wrong digit         : %d (%.3f)" % (n_wrong, n_wrong / max(1, n_need)))

    say("\n   sample failures:")
    shown = 0
    for r in rows:
        if r["needs"] and (r["ord"] is None or r["ord"] != r["k"]):
            say("      q=%-24r k=%-3d ord=%s" % (r["q"], r["k"], r["ord"]))
            shown += 1
            if shown >= 8:
                break

    # ---- a fix candidate: prefer the digit run that FOLLOWS an ordinal marker ----
    say("\n   -- fix test: prefer a digit run after 第/编号/号 --")
    import re

    def read_ordinal_fixed(text):
        # prefer '第 N' / '编号 N' / 'N 号'
        m = re.search(r"第\s*(\d+)", text)
        if m:
            return int(m.group(1))
        m = re.search(r"编号\s*(\d+)", text)
        if m:
            return int(m.group(1))
        m = re.search(r"(\d+)\s*号", text)
        if m:
            return int(m.group(1))
        return OC.read_ordinal(text)

    n_ok2 = n_none2 = n_wrong2 = 0
    for r in rows:
        if not r["needs"]:
            continue
        v = read_ordinal_fixed(r["q"])
        if v is None:
            n_none2 += 1
        elif v != r["k"]:
            n_wrong2 += 1
        else:
            n_ok2 += 1
    say("      fixed: correct %d (%.3f), none %d, wrong %d"
        % (n_ok2, n_ok2 / max(1, n_need), n_none2, n_wrong2))

    out = {"need": n_need, "ok": n_ok, "none": n_none, "wrong": n_wrong,
           "ok_rate": round(n_ok / max(1, n_need), 3),
           "fixed_ok": n_ok2, "fixed_rate": round(n_ok2 / max(1, n_need), 3)}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
