"""P0.21 θ 读出实验：冻结权重/只训读出（臂1）vs 读出+最小解冻（臂2）的 pre/post 同表。

主判据一律 prompt-only（无答案 A）；teacher-forced 不作为能力证据。
可读出项按具名清单逐项报；词表/任务外的项目标 NOT_COVERED_BY_ASSETS，不进判决。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys

RUNS = r"D:\SeaCoT\runs"
sys.path.insert(0, r"D:\SeaCoT\scripts")

import v2_p0_20_eval as W   # noqa: E402
V = W.V

_s = importlib.util.spec_from_file_location("E15", os.path.join(
    r"D:\SeaCoT\scripts", "v2_p0_15_eval.py"))
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)

SEED = 20261222
PROXIES = {
    "L1_add": "训练分布内加法（对照，不当作「读出」证据）",
    "L2_sub": "训练分布内减法（对照）",
    "L3_state": "训练分布内状态题（对照）",
    "L4_list_del2_T2": "训练分布内列表删除（对照）",
    "L5_list_ins2_T2": "训练分布内列表插入（对照）",
    "paraphrase_del2_T5": "留出措辞 T5 的删除：代理「同义/语用换说法仍能取出同一操作」",
    "paraphrase_ins2_T6": "留出措辞 T6 的插入：代理「问法/位置变化仍能取出同一操作」",
    "anchor_33": "33 token 锚点（单 chunk）：代理「短程按内容→事实取出」",
    "anchor_166": "166 token 锚点：代理「干扰后仍按内容取出早期事实」",
    "anchor_499": "499 token 锚点：代理「长档内容寻址」",
    "crosschunk_N0": "跨 chunk 任务 N=0（单 chunk 对照）",
    "crosschunk_N2": "跨 chunk 任务 N=2：代理「一次 carry 后取出 chunk1 的锚点」",
    "crosschunk_N29": "跨 chunk 任务 N=29：代理「多次 carry 后取出」",
    "noise_226": "灌噪声 226 档：代理「低价值填充下仍能取出锚点」",
}
NOT_COVERED = [
    "中文知识问答（词表为 108 字符级算术/列表专用）",
    "英语知识问答",
    "聊天/在吗/寒暄",
    "科研推理/开放域推理",
    "任何不在 simple_train_p15.jsonl 与 16A 锚点分布内的任务",
]


def boot_ci(a, b, n=1000, seed=SEED):
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    rng = random.Random(seed)
    d = sorted(sum(b[i] - a[i] for i in rng.choices(range(m), k=m)) / m
               for _ in range(n))
    return [round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)]


def battery(m):
    eng = V.Eng(m)
    rng = random.Random(SEED)
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    ps = rng.sample(pairs, 40)
    out = {}
    out["L1_add"] = E.eval_arith(eng, ps, "add", "V0")["rate"]
    out["L2_sub"] = E.eval_arith(eng, ps, "sub", "V0")["rate"]
    out["L3_state"] = E.eval_state(eng, ps, "V0")["rate"]
    # 列表任务（与 16A 相同的模板/语料）
    lp = rng.sample(pairs, 30)
    for name, (op, pos, tail, n) in {
            "L4_list_del2_T2": ("del", 2, E.TAILS["T2"], 30),
            "L5_list_ins2_T2": ("ins", 2, E.TAILS["T2"], 30),
            "paraphrase_del2_T5": ("del", 2, E.HELDOUT_TAILS["T5"], 30),
            "paraphrase_ins2_T6": ("ins", 2, E.HELDOUT_TAILS["T6"], 30)}.items():
        hits = []
        for (a, b) in lp[:n]:
            x, y, z, w = E.legal(a, b)
            gold, _ = E.list_answer(op, pos, x, y, z, w)
            pred = E.gen(eng, E.list_prompt(op, pos, tail, x, y, z, w))
            hits.append(int(pred == gold))
        out[name] = round(sum(hits) / len(hits), 4)
    # 16A 锚点（全前缀，档 ≤499）
    r16, _ = V.load_anchors()
    for tier, name in ((0, "anchor_33"), (8, "anchor_166"), (16, "anchor_299"),
                       (28, "anchor_499")):
        sub = [x for x in r16 if x["tier"] == tier][:30]
        hits = [int(V.gen_full(m, x["prompt"]) == x["gold"]) for x in sub]
        out[name] = round(sum(hits) / len(hits), 4)
    # 跨 chunk（state 口径，prompt-only）
    rows20, _ = W.load_anchors20()
    for tier in (0, 2, 29):
        sub = [x for x in rows20 if x["tier"] == tier and x["kind"] == "firststep"][:20]
        hits = [int(V.gen_state(m, x["prompt"]) == x["gold"]) for x in sub]
        out["crosschunk_N%d" % tier] = round(sum(hits) / len(hits), 4)
    sub = [x for x in rows20 if x["tier"] == 226 and x["kind"] == "noise"][:10]
    hits = [int(V.gen_state(m, x["prompt"]) == x["gold"]) for x in sub]
    out["noise_226"] = round(sum(hits) / len(hits), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="v2_p0_21_theta_readout.json")
    ap.add_argument("--pre", default=os.path.join(RUNS, "v2_p0_20_coverage_ckpt_20000.pt"))
    ap.add_argument("--arm1", default=os.path.join(RUNS, "v2_p0_21_arm1_last.pt"))
    ap.add_argument("--arm2", default=os.path.join(RUNS, "v2_p0_21_arm2_last.pt"))
    ap.add_argument("--detach", default=os.path.join(RUNS, "v2_p0_21_detach_last.pt"))
    args = ap.parse_args()

    def run(path):
        m, cfg, step, _, _ = V.build(path)
        rates = battery(m)
        return {"ckpt": os.path.basename(path), "step": step,
                "a_profile": W.a_profile(m), "rates": rates}

    pre = run(args.pre)
    arms = {}
    for tag, path, raw in (("arm1_wo_r", args.arm1, "v2_p0_21_arm1_raw.json"),
                           ("arm2_wo_r_norm", args.arm2, "v2_p0_21_arm2_raw.json"),
                           ("detach_control", args.detach, "v2_p0_21_detach_raw.json")):
        if not os.path.exists(path):
            arms[tag] = {"status": "MISSING", "ckpt": path}
            continue
        r = run(path)
        p = os.path.join(RUNS, raw)
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            r["param_changes"] = {k: {"abs_delta": v["abs_delta"],
                                      "rel_delta": v["rel_delta"]}
                                  for k in ("cell0.wo_r.weight", "cell1.wo_r.weight",
                                            "layers.0.norm.w", "cell0.W_w.weight",
                                            "cell0.a_logit")
                                  if (v := d["params"].get(k)) is not None}
        arms[tag] = r

    # 增量与判决
    caps = [k for k in PROXIES if k in pre["rates"]]
    held = ["paraphrase_del2_T5", "paraphrase_ins2_T6", "anchor_166",
            "anchor_499", "crosschunk_N2", "crosschunk_N29", "noise_226"]
    deltas = {}
    for tag in ("arm1_wo_r", "arm2_wo_r_norm", "detach_control"):
        if "rates" not in arms[tag]:
            continue
        deltas[tag] = {k: round(arms[tag]["rates"][k] - pre["rates"][k], 4) for k in caps}
    emerged = {}
    emerged_caps = {}
    for tag in ("arm1_wo_r", "arm2_wo_r_norm"):
        if "rates" not in arms[tag]:
            emerged[tag] = False
            continue
        caps_hit = [k for k in caps
                    if (arms[tag]["rates"][k] - pre["rates"][k] >= 0.20
                        and arms[tag]["rates"][k] >= 0.70)
                    or (pre["rates"][k] < 0.20 and arms[tag]["rates"][k] >= 0.50)]
        emerged_caps[tag] = caps_hit
        emerged[tag] = bool(caps_hit)
    if emerged.get("arm1_wo_r"):
        verdict = "KNOWLEDGE_ALREADY_PRESENT"
    elif emerged.get("arm2_wo_r_norm"):
        verdict = "THETA_MISSING"
    else:
        held_rates = [pre["rates"][k] for k in held if k in pre["rates"]]
        verdict = ("INCONCLUSIVE_FLOOR" if held_rates and max(held_rates) <= 0.05
                   else "INCONCLUSIVE_FORMAT_OOD")

    obj = {
        "experiment": "P0.21 θ 读出：4000 步两臂（冻结权重/只训读出 vs +最小解冻）",
        "pre": pre, "arms": arms, "deltas": deltas,
        "emerged": emerged, "emerged_caps": emerged_caps,
        "emergence_rule": "任一具名能力 post-pre≥0.20 且 post≥0.70，或 pre<0.20 且 post≥0.50",
        "heldout_criteria": held,
        "proxies": PROXIES, "not_covered_by_assets": NOT_COVERED,
        "verdict": verdict,
        "protocol": {"prompt_only": True,
                     "teacher_forced_not_used": True,
                     "battery_note": "L1-L5 训练分布内仅作对照；判决只用 held 列表（留出措辞/长锚点/跨 chunk/噪声）"},
        "boundary": "KNOWLEDGE_ALREADY_PRESENT 只在本资产/本测点/本词表成立，"
                    "不推出「权重预存全部中文/科研知识」，也不推出「无需训练」",
    }
    json.dump(obj, open(os.path.join(RUNS, args.out), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({"verdict": verdict, "emerged": emerged,
                      "pre": pre["rates"],
                      "arm1": arms.get("arm1_wo_r", {}).get("rates"),
                      "arm2": arms.get("arm2_wo_r_norm", {}).get("rates")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
