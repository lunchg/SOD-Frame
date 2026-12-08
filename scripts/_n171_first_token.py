# -*- coding: utf-8 -*-
"""n171 副产物：首 token 是"先验+自举"还是"注意力搬运"？

用同一个 ckpt_n171_trace（在我们自己的复制任务上首 token 塌缩到 '那'），
去测主项目的训练模板——那个模板上的复制是已知 1.000 的。

判读规则（运行前固定，不事后再挑）：
  top-1 是正确答案的首位数字，且 digit mass 集中在它 -> 复制由"数字先验 + 逐位自举"驱动，
      首位靠的是分布而不是对上下文的读取
  top-1 是高频汉字（如'那'）                   -> 同一种塌缩，主项目的成功另有机制
  首位数字的 prob 与上下文里那个数字相关        -> 注意力搬运确实在起作用
  （最后一组用"同模板、只换数字"的配对实验分离：若首位分布随数字变化，就是读到了上下文）
"""
import io
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CKPT = os.path.join(ROOT, "runs", "ckpt_n171_trace.pt")
OUT = os.path.join(ROOT, "runs", "_n171_first_token.log")
_buf = io.open(OUT, "w", encoding="utf-8", newline="\n")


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
    D.make_deterministic(warn_only=True)
    model, _ = U.build_model(enc, CKPT, None)
    model.eval()
    T = 256

    def first_dist(prompt):
        p = enc.encode(prompt)
        x = torch.tensor([[0] * max(0, T - len(p)) + list(p[-T:])], device="cuda")
        with torch.no_grad():
            lg, _ = model(x, None, state_in=None, return_state=True)
        probs = torch.softmax(lg[0, -1].float(), -1)
        top = probs.topk(5)
        digit_mass = sum(float(probs[i]) for i in range(len(enc))
                         if len(enc.tokens[i]) == 1 and enc.tokens[i].isdigit())
        return ([("%r" % enc.tokens[i], round(float(pv), 3))
                 for pv, i in zip(top.values, top.indices)], round(digit_mass, 4))

    def argmax_text(prompt, n=6):
        p = enc.encode(prompt)
        cur = list(p)
        out = []
        for _ in range(n):
            x = torch.tensor([[0] * max(0, T - len(cur)) + cur[-T:]], device="cuda")
            with torch.no_grad():
                lg, _ = model(x, None, state_in=None, return_state=True)
            nx = int(lg[0, -1].argmax())
            out.append(nx)
            cur.append(nx)
        return enc.decode(out)

    # ---- A. the main-project template, answer 1234 (known 1.000) -----------------
    log("=== A. main-project template (this checkpoint, trained on a DIFFERENT task) ===")
    cases = [("邝先生住在城西的老棉纺厂家属院，门牌号是1234。", "邝先生", "1234"),
             ("郇医生住在南门外的旧粮站宿舍，门牌号是4796。", "郇医生", "4796"),
             ("訾老师住在河东的第三机械厂区，门牌号是8912。", "訾老师", "8912")]
    for body, name, want in cases:
        prompt = body + "<ask>请问%s住在哪里，门牌号是<ans>" % name
        top5, dm = first_dist(prompt)
        gen = argmax_text(prompt)
        log("  want %-5s | top5 %s | digit-mass %.3f" % (want, top5, dm))
        log("        greedy -> %r (ok=%d)" % (gen.split("。")[0], gen.split("。")[0] == want))

    # ---- B. paired: same frame, only the digits change ---------------------------
    # if the first-digit distribution tracks the answer, attention is reading the context;
    # if it is identical across answers, the first digit is a prior and the rest is bootstrap.
    log("\n=== B. paired probe: same frame, answer digits changed ===")
    for want in ("1111", "4444", "7777", "9999", "1234"):
        prompt = ("邝先生住在城西的老棉纺厂家属院，门牌号是%s。" % want
                  + "<ask>请问邝先生住在哪里，门牌号是<ans>")
        top5, dm = first_dist(prompt)
        gen = argmax_text(prompt)
        log("  answer %-5s | top5 %s | digit-mass %.3f | greedy %r"
            % (want, top5, dm, gen.split("。")[0]))

    log("\n=== C. is the first digit the ANSWER's first digit? ===")
    hits = 0
    for want in ("1111", "4444", "7777", "9999", "1234", "8888"):
        prompt = ("邝先生住在城西的老棉纺厂家属院，门牌号是%s。" % want
                  + "<ask>请问邝先生住在哪里，门牌号是<ans>")
        g = argmax_text(prompt).split("。")[0]
        ok = len(g) > 0 and g[0] == want[0]
        hits += int(ok)
        log("  answer %-5s first emitted %r  matches answer[0]=%r : %s"
            % (want, g[:1], want[0], ok))
    log("first-digit match: %d/6" % hits)

    log("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
