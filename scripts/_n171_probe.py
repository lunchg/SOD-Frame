# -*- coding: utf-8 -*-
"""throwaway probe: can Qwen2.5-1.5B-Instruct do the 4-hop shuffled-fact task? uses the
same nf4 settings as n167/n168/n170 so the numbers are comparable, and the same prompt text
the real generator will use. prints raw generations so the format is verified, not assumed.
"""
import io
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(r"D:\SeaCoT", "scripts"))
sys.path.insert(0, r"D:\SeaCoT")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

NAMES = ["张三", "李四", "王五", "赵六", "孙七", "周八", "吴九", "郑十"]
DISTRICTS = ["甲区", "乙区", "丙区", "丁区", "戊区", "己区", "庚区", "辛区"]
WARDS = ["一号片区", "二号片区", "三号片区", "四号片区",
         "五号片区", "六号片区", "七号片区", "八号片区"]
STREETS = ["东街", "西街", "南街", "北街", "前街", "后街", "上街", "下街"]


def make_case(rng, name, district, ward, street, num, pool):
    """six fact lines, shuffled so no positional shortcut exists, plus distractors."""
    lines = ["%s住%s。" % (name, district),
             "%s的警局归%s管。" % (district, ward),
             "%s的邮局在%s。" % (ward, street),
             "%s的门牌号是%s。" % (street, num)]
    distract = []
    for (n2, d2, w2, s2, num2) in pool:
        distract.append(rng.choice([
            "%s住%s。" % (n2, d2),
            "%s的警局归%s管。" % (d2, w2),
            "%s的邮局在%s。" % (w2, s2),
            "%s的门牌号是%s。" % (s2, num2),
        ]))
    body = lines + distract
    rng.shuffle(body)
    prompt = "资料：" + "".join(body) + "\n问：%s该去哪个邮局，门牌号是多少？\n答：" % name
    return prompt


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
    pool = []
    for i in range(8):
        pool.append((NAMES[(i + 3) % 8], DISTRICTS[(i + 3) % 8], WARDS[(i + 5) % 8],
                     STREETS[(i + 1) % 8], "%04d" % (1000 + i * 137)))
    cases = []
    for i in range(6):
        n = NAMES[i]
        d = DISTRICTS[i]
        w = WARDS[i]
        s = STREETS[i]
        num = "%04d" % (5200 + i * 311)
        p = make_case(rng, n, d, w, s, num, pool)
        cases.append({"prompt": p, "want_num": num, "want_street": s,
                      "trace": "%s住%s，%s归%s管，%s的邮局在%s，%s的门牌号是%s。答案：%s。" %
                               (n, d, d, w, w, s, s, num, num)})

    # batched greedy: one pass over all six, then per-case so a sample can be read
    texts = [tok.apply_chat_template([{"role": "user", "content": c["prompt"]}],
                                     tokenize=False, add_generation_prompt=True)
             for c in cases]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=80, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for c, g in zip(cases, gen):
        hit_s = c["want_street"] in g
        hit_n = c["want_num"] in g
        print("\n--- want street=%s num=%s  street_in=%s num_in=%s"
              % (c["want_street"], c["want_num"], hit_s, hit_n))
        print("    GOT: %r" % g.strip()[:160])

    print("\n---- the prompt one case actually gets ----")
    print(cases[0]["prompt"])
    print("---- the trace Qwen was NOT given (built by template, shown for the record) ----")
    print(cases[0]["trace"])
    print("\npeak %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))


if __name__ == "__main__":
    main()
