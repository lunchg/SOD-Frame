"""V2.0 · 读出通道功率审计（只读：不训练、不碰 test、不改数据）。

起因：gate 上移 CE 反而变差，且 gate_fix 的 ‖wo_r‖=0.129 只有基线 G4800 (1.173) 的 11%。
wo_r 是零初始化（sod_layer.py:121 nn.init.zeros_），500 步根本没长起来。

三个测量：
  1) wo_r 缩放扫描：wo_r *= s（s=1,2,4,8,16），CE 怎么变。
     若 s>1 持续降 CE -> 读出通路本身是对的，只是 500 步没长够（训练时长问题，不是结构问题）。
  2) gate x wo_r 联合：把 gate 与 wo_r 一起按基线比例放大，看能否追平基线 CE。
  3) dev CE 对照：基线 ckpt 在同一批 dev 上的 CE（量级基准）。

写 runs/v2_readout_channel.json。
usage: python v2_readout_channel.py
"""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

OUT = os.path.join(RUNS, "v2_readout_channel.json")
GF = os.path.join(RUNS, "v2gate_sk_500_last.pt")
BL = os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt")
N_CE = 48
SCALES = [1.0, 2.0, 4.0, 8.0, 16.0]


def ce(eng, rows):
    s = 0.0
    with torch.no_grad():
        for r in rows:
            p = eng.encode(r["prompt"]) + [2]
            a = eng.encode(r["answer"]) + [2]
            ids = torch.tensor([p + a], device="cuda")
            labels = torch.tensor([[-100] * len(p) + a], device="cuda")
            loss, _ = eng.model(ids, labels)
            s += float(loss)
    return s / len(rows)


def with_wo_scale(eng, rows, s):
    saved = [c.wo_r.weight.detach().clone() for c in eng.model.sea_cells]
    try:
        with torch.no_grad():
            for c in eng.model.sea_cells:
                c.wo_r.weight.mul_(s)
        return ce(eng, rows)
    finally:
        with torch.no_grad():
            for c, w in zip(eng.model.sea_cells, saved):
                c.wo_r.weight.copy_(w)


def with_alpha(eng, rows, a):
    saved = [float(c.alpha_r.detach()) for c in eng.model.sea_cells]
    try:
        with torch.no_grad():
            for c in eng.model.sea_cells:
                c.alpha_r.fill_(a)
        return ce(eng, rows)
    finally:
        with torch.no_grad():
            for c, v in zip(eng.model.sea_cells, saved):
                c.alpha_r.fill_(v)


def main():
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_CE]
    eng = D.Engine(GF)
    eng_b = D.Engine(BL)

    wo_norm = {tag: [round(float(c.wo_r.weight.norm()), 4) for c in e.model.sea_cells]
               for tag, e in (("gate_fix_sk", eng), ("baseline_G4800", eng_b))}
    print("||wo_r|| per cell:", wo_norm)

    base_ce = ce(eng, dev)
    bl_ce = ce(eng_b, dev)
    print("CE gate_fix %.4f | CE baseline %.4f" % (base_ce, bl_ce))

    sweep = {}
    for s in SCALES:
        c = with_wo_scale(eng, dev, s)
        sweep["%g" % s] = round(c, 4)
        print("  wo_r x%-4g -> CE %.4f  (delta %+.4f)" % (s, c, c - base_ce), flush=True)

    # 2) 联合：wo_r 放大到 8x 的同时扫 gate
    joint = {}
    for a in (-3.9359, -2.0, -1.0):
        for s in (1.0, 8.0):
            c = with_alpha(eng, dev, a)
            c2 = with_wo_scale(eng, dev, s)
            # 上面两次调用互相独立，这里重新组合一次
            saved = [x.wo_r.weight.detach().clone() for x in eng.model.sea_cells]
            sa = [float(x.alpha_r.detach()) for x in eng.model.sea_cells]
            with torch.no_grad():
                for x in eng.model.sea_cells:
                    x.alpha_r.fill_(a)
                    x.wo_r.weight.mul_(s)
            combined = ce(eng, dev)
            with torch.no_grad():
                for x, w, av in zip(eng.model.sea_cells, saved, sa):
                    x.wo_r.weight.copy_(w)
                    x.alpha_r.fill_(av)
            joint["alpha=%g,wo=%g" % (a, s)] = round(combined, 4)
            print("  joint alpha=%-7g wo_r x%-4g -> CE %.4f" % (a, s, combined), flush=True)

    best_s = min(sweep, key=lambda k: sweep[k])
    gain = base_ce - sweep[best_s]
    if gain > 0.05:
        read = ("放大 wo_r 能显著降 CE（%.4f）-> 读出通道结构是对的，"
                "500 步只是没把它长起来（零初始化 + 步数不足）；这是训练时长问题，不是结构问题" % gain)
        branch = "不要上 C，也不必修 V 通路；延长训练（或给 wo_r 非零初始化/更大 LR）即可"
    elif gain > 0.01:
        read = "放大 wo_r 有中等收益（%.4f）-> 读出通道偏弱" % gain
        branch = "延长训练可见效，但需先确认 4800 步基线也弱"
    else:
        read = "放大 wo_r 无收益（%.4f）-> 读出内容本身没答案，问题在 S_K/update" % gain
        branch = "按用户第二步走：改 V 通路或上 C"

    out = {
        "experiment": "V2.0 · 读出通道功率审计（只读，不训练）",
        "dev_samples": N_CE,
        "wo_r_norm_per_cell": wo_norm,
        "ce": {"gate_fix_sk": round(base_ce, 4), "baseline_G4800": round(bl_ce, 4)},
        "wo_r_scale_sweep": sweep,
        "joint_alpha_wo_sweep": joint,
        "best_scale": float(best_s),
        "best_gain_vs_scale1": round(gain, 4),
        "reading": read,
        "recommended_branch": branch,
        "why": ("wo_r 在 sod_layer.py:121 是 nn.init.zeros_ 零初始化，"
                "gate_fix 只训了 500 步 -> ‖wo_r‖=%.3f；基线训 4800 步 -> ‖wo_r‖=%.3f"
                % (wo_norm["gate_fix_sk"][0], wo_norm["baseline_G4800"][0])),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nREADING:", read)
    print("BRANCH:", branch)
    print("written", OUT)


if __name__ == "__main__":
    main()
