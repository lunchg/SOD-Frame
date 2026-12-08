# -*- coding: utf-8 -*-
"""probe 5: how many of Qwen's traces are usable, and how much surface variety is in them?

acceptance, defined before the run and not tuned after it:
    the output contains the chain number, AND the chain's person, district and street
    (i.e. the trace actually walks the three hops) -- no marker requirement, because Qwen
    legitimately words the conclusion as "因此，…门牌号是43".
variety: distinct normalised surfaces, which is what decides whether a 15.5M student can
learn the format at all (n164: the same model learned 12 template families at 0.975).
"""
import os
import sys

import torch

sys.path.insert(0, r"D:\SeaCoT")
sys.path.insert(0, os.path.join(r"D:\SeaCoT", "scripts"))
import v2_n171_distill as G          # noqa: E402
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYS = ("你是严谨的推理助手。照示例的格式，只输出一行推理，不要编号列表，不要解释。"
       "资料里的句子要原样照抄，不要改写。最后写出答案。")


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

    cases = G.build_dataset(7, 120)
    texts = []
    for c in cases:
        ex = G.build_dataset(3000 + c["style"], 1, shapes=["4d"], styles=[c["style"]],
                             q_index=0, fhints=[0, 0, 0])[0]
        user = ("示例：\n%s\n答：%s\n\n现在请按同样的格式回答：\n%s\n答："
                % (ex["prompt"], ex["trace"], c["prompt"]))
        texts.append(tok.apply_chat_template(
            [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True))

    gen = []
    for s in range(0, len(texts), 16):
        enc = tok(texts[s:s + 16], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=80, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        gen += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    acc = 0
    by_style = {}
    surfaces = {}
    for c, g in zip(cases, gen):
        g = g.strip().replace("\n", " ")
        has_num = c["num"] in g
        has_chain = (c["name"] in g and c["district"] in g and c["street"] in g)
        ok = has_num and has_chain
        acc += ok
        st = c["style"]
        by_style.setdefault(st, [0, 0])
        by_style[st][0] += ok
        by_style[st][1] += 1
        # normalise for variety: replace the entities with placeholders
        key = g.replace(c["name"], "N").replace(c["district"], "D")
        key = key.replace(c["street"], "S").replace(c["num"], "V")
        surfaces[key] = surfaces.get(key, 0) + 1

    n = len(cases)
    print("accepted %d/%d = %.3f" % (acc, n, acc / n))
    print("by style: %s" % {("S%d" % (k + 1)): "%d/%d" % tuple(v)
                            for k, v in sorted(by_style.items())})
    print("distinct normalised surfaces: %d over %d accepted-ish records"
          % (len(surfaces), n))
    for k, v in sorted(surfaces.items(), key=lambda kv: -kv[1])[:12]:
        print("   %3d  %r" % (v, k[:120]))
    print("\nsample outputs:")
    for c, g in list(zip(cases, gen))[:5]:
        print("  S%d want %-6s %r" % (c["style"] + 1, c["num"], g.strip()[:130]))


if __name__ == "__main__":
    main()
