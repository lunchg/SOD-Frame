# -*- coding: utf-8 -*-
"""首 token 机制判定：注意力搬运（A） / 数字先验+自举（B） / 不进入数字空间（C）

对每个 checkpoint 跑同一组 6 个答案，固定模板只换数字。判据在运行前固定：

  A 真复制    P(correct_first_digit) 高且集中；换答案 top-1 跟着变；数字总概率 ~1
  B 数字先验  数字总概率高但 top-1 换答案不变；正确率靠"首数字恰好高频"
  C 未入数字  数字总概率 < 0.1；top-1 是汉字

同时打印 top1-top2 间隔，因为"top-1 对了但只领先 0.02"和"领先 0.6"是两种机制。
"""
import io
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = os.path.join(ROOT, "runs", "_n171_prior_vs_copy.log")
_buf = io.open(OUT, "w", encoding="utf-8", newline="\n")

CKPTS = [("ckpt_n152_refuse", os.path.join(ROOT, "runs", "ckpt_n152_refuse.pt")),
         ("ckpt_n171_trace", os.path.join(ROOT, "runs", "ckpt_n171_trace.pt"))]

ANSWERS = ["1111", "4444", "7777", "9999", "1234", "8642"]
FRAME = "%s住在城西的老棉纺厂家属院，门牌号是%s。<ask>请问%s住在哪里，门牌号是<ans>"
NAME = "邝先生"


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    _buf.write(line + "\n")
    _buf.flush()


def main():
    import determinism as D
    import measure_util as U
    import oc_enc
    enc = oc_enc.OCEncoder()
    digits = {d: i for d, i in ((str(k), enc.stoi[str(k)]) for k in range(10))}
    T = 256

    def prompt(ans):
        return FRAME % (NAME, ans, NAME)

    def probe(model, ans):
        p = enc.encode(prompt(ans))
        x = torch.tensor([[0] * max(0, T - len(p)) + list(p[-T:])], device="cuda")
        with torch.no_grad():
            lg, _ = model(x, None, state_in=None, return_state=True)
        probs = torch.softmax(lg[0, -1].float(), -1)
        top = probs.topk(5)
        dsum = sum(float(probs[i]) for i in digits.values())
        dprob = {k: float(probs[i]) for k, i in digits.items()}
        first = ans[0]
        p_correct = dprob[first]
        others = [v for k, v in dprob.items() if k != first]
        return {"top": [("%r" % enc.tokens[i], round(float(pv), 3))
                        for pv, i in zip(top.values, top.indices)],
                "digit_mass": round(dsum, 4),
                "p_correct_first": round(p_correct, 4),
                "max_other_digit": round(max(others), 4),
                "ratio": round(p_correct / max(max(others), 1e-9), 2),
                "argmax_is_correct_digit": int(top.indices[0].item() == digits[first]),
                "argmax_tok": enc.tokens[top.indices[0].item()],
                "gap12": round(float(top.values[0] - top.values[1]), 4),
                "digit_probs": {k: round(v, 3) for k, v in dprob.items()}}

    def greedy(model, ans, n=6):
        p = enc.encode(prompt(ans))
        cur = list(p)
        out = []
        for _ in range(n):
            x = torch.tensor([[0] * max(0, T - len(cur)) + cur[-T:]], device="cuda")
            with torch.no_grad():
                lg, _ = model(x, None, state_in=None, return_state=True)
            nx = int(lg[0, -1].argmax())
            out.append(nx)
            cur.append(nx)
        return enc.decode(out).split("。")[0]

    D.make_deterministic(warn_only=True)
    for tag, path in CKPTS:
        if not os.path.exists(path):
            log("MISSING %s" % path)
            continue
        model, _ = U.build_model(enc, path, None)
        model.eval()
        log("\n" + "=" * 96)
        log("== %s ==" % tag)
        log("%-6s %-8s %-9s %-11s %-7s %-6s %-6s %s"
            % ("answer", "top1", "dig-mass", "P(correct)", "P(max¬)", "ratio", "gap12", "greedy"))
        rows = []
        for ans in ANSWERS:
            r = probe(model, ans)
            g = greedy(model, ans)
            r["answer"] = ans
            r["greedy"] = g
            r["greedy_ok"] = int(g == ans)
            rows.append(r)
            log("%-6s %-8s %-9.4f %-11.4f %-7.4f %-6.2f %-6.3f %r (ok=%d)"
                % (ans, r["argmax_tok"], r["digit_mass"], r["p_correct_first"],
                   r["max_other_digit"], r["ratio"], r["gap12"], g, r["greedy_ok"]))
        log("  top-5 per answer:")
        for r in rows:
            log("    %s -> %s" % (r["answer"], r["top"]))
        log("  digit mass per answer: %s"
            % {r["answer"]: r["digit_mass"] for r in rows})
        log("  P(correct first digit) per answer: %s"
            % {r["answer"]: r["p_correct_first"] for r in rows})
        dm = [r["digit_mass"] for r in rows]
        pc = [r["p_correct_first"] for r in rows]
        log("  SUMMARY %s: digit-mass median %.4f | mean P(correct) %.4f | "
            "argmax==correct %d/%d | greedy exact %d/%d"
            % (tag, sorted(dm)[len(dm) // 2], sum(pc) / len(pc),
               sum(r["argmax_is_correct_digit"] for r in rows), len(rows),
               sum(r["greedy_ok"] for r in rows), len(rows)))
        if dm[len(dm) // 2] < 0.1:
            mech = "C 未进入数字空间（数字总概率 < 0.1）"
        elif sum(r["argmax_is_correct_digit"] for r in rows) >= 5:
            mech = "A 注意力搬运（换答案 top-1 跟着变）"
        else:
            mech = "B 数字先验/格式偏置（数字概率不低但不是正确那个）"
        log("  -> 机制判定: %s" % mech)
        del model
        torch.cuda.empty_cache()

    log("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
