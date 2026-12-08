# -*- coding: utf-8 -*-
"""probe 4: force the trace into a small learnable format WITHOUT letting a local template
write it, by instructing Qwen to copy the material's sentences verbatim.

compliance is defined as: the output opens with the style's own opening AND contains the
chain's number after an answer marker. That is the property the 15.5M student has to be able
to learn; if compliance is low the traces are unlearnable prose and the arm measures nothing.
"""
import os
import sys

import torch

sys.path.insert(0, r"D:\SeaCoT")
sys.path.insert(0, os.path.join(r"D:\SeaCoT", "scripts"))
import v2_n171_distill as G          # noqa: E402
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYS = ("你是严谨的推理助手。严格模仿示例的格式，只输出一行。"
       "资料里的句子必须原样照抄，一个字都不要换。不要解释，不要加别的话。")

OPEN = ["", "先看", "步骤一：", "第一步查"]
MARKER = ["答案：", "所以答案是", "答案是", "答案是"]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()

    cases = G.build_dataset(0, 20)
    texts = []
    for c in cases:
        st = c["style"]
        exs = G.build_dataset(2000 + st, 2, shapes=["4d", "3d"], styles=[st],
                              q_index=0, fhints=[0, 0, 0])
        shots = "\n\n".join("示例：\n%s\n答：%s" % (e["prompt"], e["trace"]) for e in exs)
        user = ("%s\n\n现在请按同样的格式回答：\n%s\n答：" % (shots, c["prompt"]))
        texts.append(tok.apply_chat_template(
            [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True))

    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=80, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    ok = 0
    for c, g in zip(cases, gen):
        g = g.strip().replace("\n", " ")
        st = c["style"]
        starts = g.startswith(OPEN[st]) if OPEN[st] else True
        answers = c["num"] in g
        # the fact sentences must be verbatim: check the chain's three lines appear
        verbatim = sum(1 for f in c["fact_lines"] if f in g)
        comp = starts and answers and verbatim == 3
        ok += comp
        print("\n S%d %-6s want %-6s comp=%s start=%s ans=%s verbatim=%d/3 len=%d"
              % (st + 1, c["shape"], c["num"], comp, starts, answers, verbatim, len(g)))
        print("    want: %r" % c["trace"])
        print("    got : %r" % g[:140])
    print("\ncompliant %d/%d" % (ok, len(cases)))


if __name__ == "__main__":
    main()
