# -*- coding: utf-8 -*-
"""probe 2: the 3-hop chain lookup with a STRICT output format and unique facts.

chain: person -> district -> street -> door number.  answer is the door number, so digit
shapes (2/3/4/5 chars, leading digit) can be measured the way n163/n164 require.
facts are unique per left-hand side, so there is no ambiguous re-derivation and a wrong
number is unambiguously a lookup failure rather than a parsing artefact.
"""
import os
import random
import sys
import time

import torch

sys.path.insert(0, r"D:\SeaCoT")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

NAMES = ["张三", "李四", "王五", "赵六", "孙七", "周八", "吴九", "郑十",
         "冯甲", "陈乙", "褚二", "卫三"]
DISTRICTS = ["甲区", "乙区", "丙区", "丁区", "戊区", "己区", "庚区", "辛区"]
STREETS = ["东街", "西街", "南街", "北街", "前街", "后街", "上街", "下街"]

FEWSHOT = (
    "资料：王五住乙区。丁区的邮局在前街。乙区的邮局在西街。前街的门牌号是409。"
    "西街的门牌号是7311。\n问：王五该去哪个邮局，门牌号是多少？\n"
    "答：王五住乙区。乙区的邮局在西街。西街的门牌号是7311。答案：7311。"
)


def num_of_shape(rng, kind):
    if kind == "2d":
        return "%02d" % rng.randrange(10, 100)
    if kind == "3d":
        return "%03d" % rng.randrange(100, 1000)
    if kind == "4d":
        return "%04d" % rng.randrange(1000, 10000)
    if kind == "5d":
        return "%05d" % rng.randrange(10000, 100000)
    if kind == "leading9":
        return "9%03d" % rng.randrange(0, 1000)
    raise KeyError(kind)


def build(rng, name, district, street, num, others):
    facts = ["%s住%s。" % (name, district), "%s的邮局在%s。" % (district, street),
             "%s的门牌号是%s。" % (street, num)]
    pool = []
    for (n2, d2, s2, v2) in others:
        if n2 == name or d2 == district or s2 == street:
            continue
        pool += ["%s住%s。" % (n2, d2), "%s的邮局在%s。" % (d2, s2),
                 "%s的门牌号是%s。" % (s2, v2)]
    rng.shuffle(pool)
    body = facts + pool[:5]
    rng.shuffle(body)
    return ("资料：" + "".join(body) + "\n问：%s该去哪个邮局，门牌号是多少？" % name), facts


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    print("loaded %.1fs peak %.2f GB" % (time.time() - t0,
                                         torch.cuda.max_memory_allocated() / 1e9))

    rng = random.Random(0)
    kinds = ["2d", "3d", "4d", "5d", "leading9", "4d"]
    cases = []
    for i in range(6):
        others = []
        for j in range(4):
            others.append((NAMES[(i + 1 + j) % 12], DISTRICTS[(i + 2 + j) % 8],
                           STREETS[(i + 1 + j) % 8], num_of_shape(rng, "4d")))
        prompt, facts = build(rng, NAMES[i], DISTRICTS[i], STREETS[i],
                              num_of_shape(rng, kinds[i]), others)
        cases.append({"prompt": prompt, "want": cases and None, "facts": facts,
                      "kind": kinds[i], "num": facts[2].split("是")[1].rstrip("。")})

    texts = [tok.apply_chat_template(
        [{"role": "system", "content": "你是严谨的推理助手。只输出推理过程和答案，不要解释。"},
         {"role": "user", "content": "示例：\n" + FEWSHOT + "\n\n现在请回答：\n" + c["prompt"]}],
        tokenize=False, add_generation_prompt=True) for c in cases]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=64, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    hits = 0
    for c, g in zip(cases, gen):
        g = g.strip()
        ok = c["num"] in g
        hits += ok
        print("\n--- %-9s want %-6s hit=%s" % (c["kind"], c["num"], ok))
        print("    facts: %s" % "".join(c["facts"]))
        print("    GOT : %r" % g[:150])
    print("\n%d/%d" % (hits, len(cases)))
    print("\n==== one full prompt ====")
    print(texts[0])
    print("\npeak %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))


if __name__ == "__main__":
    main()
