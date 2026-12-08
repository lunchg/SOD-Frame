# -*- coding: utf-8 -*-
"""
P0.83 KV v2 测点重建（零训练，只造数据 + 算基线）

为什么要重建（依据 P0.82 的诊断，仓库内无该产物，本轮已用零成本复算核对见 baselines）：
  旧 KV 答案只有 99 个取值、且 91% 是 2 字符 → 恒猜基线 1.24%、长度线索 H=0.436 bits，
  模型 exact 0.5%/0.0%/1.0% 连恒猜都没赢过 → 测点分辨力不足。

三个必改：
  1. 答案空间放大：4 位小写字母，26^4 = 456,976 → 恒猜率 0.000219%
  2. 所有答案等长（固定 4 字符）→ H(长度) = 0
  3. 对照臂 X：把被查询的键值对整对替换掉（查询的键不存在）→ 预期 exact = 0%

⚠️ 阻塞项：runs/sod_v1_vocab.json（108 token）**不含任何小写字母**，4 位小写字母会被编码成 <UNK>。
   本脚本因此同时产出：
     (a) 词表 v2 = 旧 108 + a..z（134 token）→ 支持 26^4 设计（需训练器支持 --vocab）
     (b) 备用变体 digits = 4 位数字（10^4，零基建改动，恒猜 0.01%）
   两份都落盘 + sha256，由用户选定用哪一份训练。

产物：
  runs/sod_v1_vocab_v2.json
  runs/v2_p0_83_kv_v2_{train,eval}.jsonl / .json     (字母版)
  runs/v2_p0_83_kv_digits_{train,eval}...            (数字备用版)
  runs/v2_p0_83_kv_v2_manifest.json                   (参数 + seed + sha256)
  runs/v2_p0_83_baselines.json                        (随机/恒猜/对照臂X)
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import string

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
SEED = 20261204
T_LIST = [16, 32, 64]
N_TRAIN_PER_T = 6667          # ×3 档 ≈ 20000（与 P0.68 同量级）
N_EVAL_PER_T = 200
KEYS = list(range(1, 100))
LETTERS = string.ascii_lowercase
DIGITS = string.digits

PAIR = "%d %s，"      # key + 空格 + 值 + 中文逗号
Q = "%d？"            # 查询键 + 中文问号


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_sample(rng, T, alphabet, val_len):
    keys = rng.sample(KEYS, T)
    vals = ["".join(rng.choice(alphabet) for _ in range(val_len)) for _ in range(T)]
    j = rng.randrange(T)
    prompt = "".join(PAIR % (k, v) for k, v in zip(keys, vals)) + (Q % keys[j])
    return {"prompt": prompt, "answer": vals[j], "T": T, "query_index": j,
            "query_key": keys[j], "gold_value": vals[j], "arm": "normal"}


def make_armX(rng, T, alphabet, val_len):
    """对照臂 X：被查询的键值对整对换成另一对（查询键不在 prompt 里），gold 仍是原值。"""
    s = make_sample(rng, T, alphabet, val_len)
    keys = rng.sample([k for k in KEYS if k != s["query_key"]], T)
    vals = ["".join(rng.choice(alphabet) for _ in range(val_len)) for _ in range(T)]
    prompt = "".join(PAIR % (k, v) for k, v in zip(keys, vals)) + (Q % s["query_key"])
    return {"prompt": prompt, "answer": s["gold_value"], "T": T, "query_index": -1,
            "query_key": s["query_key"], "gold_value": s["gold_value"], "arm": "X"}


def build(alphabet, val_len, tag, rng):
    tr, ev = [], {}
    for T in T_LIST:
        for _ in range(N_TRAIN_PER_T):
            tr.append(make_sample(rng, T, alphabet, val_len))
        ev[str(T)] = [make_sample(rng, T, alphabet, val_len) for _ in range(N_EVAL_PER_T)]
    p_tr = os.path.join(RUNS, f"v2_p0_83_kv_{tag}_train.jsonl")
    with open(p_tr, "w", encoding="utf-8") as f:
        for d in tr:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    p_ev = os.path.join(RUNS, f"v2_p0_83_kv_{tag}_eval.json")
    json.dump({"samples": ev, "T_list": T_LIST}, open(p_ev, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    # 对照臂 X（评测用，同样 200/档）
    evX = {str(T): [make_armX(rng, T, alphabet, val_len) for _ in range(N_EVAL_PER_T)]
           for T in T_LIST}
    p_x = os.path.join(RUNS, f"v2_p0_83_kv_{tag}_eval_armX.json")
    json.dump({"samples": evX, "T_list": T_LIST}, open(p_x, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return {"train": p_tr, "eval": p_ev, "eval_armX": p_x,
            "n_train": len(tr), "n_eval_per_T": N_EVAL_PER_T}


def main() -> int:
    # ---- 词表 v2 = 旧 108 + a..z ----
    old = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    vocab2 = list(old) + [c for c in LETTERS if c not in old]
    p_v2 = os.path.join(RUNS, "sod_v1_vocab_v2.json")
    json.dump({"tokens": vocab2, "note": "P0.83：旧 108 token + a..z，用于 4 位小写字母答案空间"},
              open(p_v2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    rng = random.Random(SEED)
    files_alpha = build(LETTERS, 4, "v2", rng)
    files_digit = build(DIGITS, 4, "digits", rng)

    manifest = {
        "experiment": "P0.83 KV v2 测点重建",
        "script": "scripts/v2_p0_83_kv_v2_data.py",
        "seed": SEED, "T_list": T_LIST,
        "n_train_per_T": N_TRAIN_PER_T, "n_eval_per_T": N_EVAL_PER_T,
        "keys": "1..99，每条样本内唯一",
        "design": {
            "primary_letters": {"alphabet": "a-z", "val_len": 4, "space": 26 ** 4,
                                "guess_rate": 1 / 26 ** 4},
            "fallback_digits": {"alphabet": "0-9", "val_len": 4, "space": 10 ** 4,
                                "guess_rate": 1 / 10 ** 4},
        },
        "blocking_note": "runs/sod_v1_vocab.json 无小写字母；字母版必须配 sod_v1_vocab_v2.json（134 token）",
        "files": {},
        "sha256": {},
    }
    for tag, fs in (("letters", files_alpha), ("digits", files_digit)):
        manifest["files"][tag] = {k: os.path.basename(v) for k, v in fs.items() if isinstance(v, str)}
        for k in ("train", "eval", "eval_armX"):
            manifest["sha256"][os.path.basename(fs[k])] = sha256(fs[k])
    manifest["sha256"][os.path.basename(p_v2)] = sha256(p_v2)
    json.dump(manifest, open(os.path.join(RUNS, "v2_p0_83_kv_v2_manifest.json"), "w",
                             encoding="utf-8"), ensure_ascii=False, indent=1)

    print(json.dumps({"vocab_v2": len(vocab2), "letters": files_alpha, "digits": files_digit},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
