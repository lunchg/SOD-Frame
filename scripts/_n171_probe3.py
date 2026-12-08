# -*- coding: utf-8 -*-
"""probe 3: does a per-style few-shot force Qwen into ONE canonical trace format?

Why this matters for the experiment: if each record's trace is unique free-form Qwen prose
("根据题目信息： 1. … 因此，…"), a 15.5M character-level student cannot learn a format -- it
would have to imitate arbitrary text -- and the trace-vs-no-trace comparison would measure
format imitation instead of the multi-hop procedure. So the trace must be in a small, fixed
set of styles, and every style must be produced by Qwen rather than by a local template.
"""
import os
import random
import sys
import time

import torch

sys.path.insert(0, r"D:\SeaCoT")
sys.path.insert(0, os.path.join(r"D:\SeaCoT", "scripts"))
import v2_n171_distill as G          # noqa: E402
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

SYS = ("你是严谨的推理助手。严格按示例的措辞格式输出，只输出一行，"
       "不要编号列表，不要解释，不要加任何别的话。")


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
        ex = G.build_dataset(1000 + c["style"], 1, shapes=["4d"],
                             styles=[c["style"]], q_index=0, fhints=[0, 0, 0])[0]
        user = ("示例：\n%s\n答：%s\n\n现在请按同样的格式回答：\n%s\n答："
                % (ex["prompt"], ex["trace"], c["prompt"]))
        texts.append(tok.apply_chat_template(
            [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True))

    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=72, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    ok = 0
    for c, g in zip(cases, gen):
        g = g.strip()
        compliant = ("答案：" in g) and c["num"] in g.split("答案：")[-1][:8]
        ok += compliant
        print("\n S%d %-6s want %-6s compliant=%s" % (c["style"] + 1, c["shape"], c["num"],
                                                      compliant))
        print("    want trace: %r" % c["trace"])
        print("    QWEN      : %r" % g[:130])
    print("\ncompliant %d/%d" % (ok, len(cases)))
    print("\n==== one full user message ====")
    print(texts[0][-700:])


def example_body(c):
    return ""


if __name__ == "__main__":
    main()
