"""V2.0 · 槽浪费诊断（纯推理，不训练）：slot0 / slot7 为什么被浪费。

1.0OC-lite 4800 步的 A_r 槽使用率：
    [0.0298, 0.1332, 0.2416, 0.1117, 0.2497, 0.0559, 0.1477, 0.0303]
  slot0 (0.030) 与 slot7 (0.030) 几乎不被选，均匀应为 0.125。

三项：
  1) 8 个槽的初始化范数 —— e_id / q_slot / wv_t_slot 的每槽 L2
  2) 训练后 8 个槽的 A_r 平均权重 + S8 的槽间 cos 矩阵
  3) L_contrast 对每个槽的梯度范数

判读：
  初始化范数不同 -> 初始化问题
  初始化相同但训练后分化 -> 梯度问题（L_contrast 未均匀作用）

写 runs/v2_slot_waste_diag.json。
usage: python v2_slot_waste_diag.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

OUT = os.path.join(RUNS, "v2_slot_waste_diag.json")

CKS = {
    "1.0oc_lite_4800": os.path.join(RUNS, "v2_10oc_4800_last.pt"),
    "1.0oc_lite_d4800": os.path.join(RUNS, "v2_10oc_4800_d4800_last.pt"),
    "0.5oc_4800": os.path.join(RUNS, "v2_05oc_lr2e5_4800_last.pt"),
}

N_SAMPLES = 40
N_GRAD = 6


def slot_norms(cell):
    """每个槽的 L2 范数：e_id / q_slot / wv_t_slot / wq_slot / wk_slot / wv_slot。"""
    def per_slot(t):
        if t is None:
            return None
        return [round(float(t[i].float().norm()), 4) for i in range(t.shape[0])]

    out = {
        "e_id": per_slot(getattr(cell, "e_id", None)),
        "q_slot": per_slot(getattr(cell, "q_slot", None)),
        "wv_t_slot": per_slot(getattr(cell, "wv_t_slot", None)),
        "wq_slot": per_slot(getattr(cell, "wq_slot", None)),
        "wk_slot": per_slot(getattr(cell, "wk_slot", None)),
        "wv_slot": per_slot(getattr(cell, "wv_slot", None)),
    }
    return out


def trained_stats(eng, rows, n=N_SAMPLES):
    """训练后：A_r 平均权重（每槽）+ Argmax 使用率 + S8 槽间 cos 矩阵。"""
    cell = eng.model.sea_cells[0]
    weights = None
    hits = None
    S8s = []
    with torch.no_grad():
        for r in rows[:n]:
            ids = torch.tensor([eng.encode(r["prompt"]) + [2]], device="cuda")
            eng.model(ids)
            A = cell._saved.get("A_r")
            if A is not None:
                w = A[0].mean(0)                       # [slots] 平均权重
                weights = w if weights is None else weights + w
                h = torch.bincount(A[0].argmax(-1).cpu(), minlength=A.shape[-1]).float()
                hits = h if hits is None else hits + h
            st = cell._saved.get("states")
            if st is not None:
                S8s.append(st[-1][0].float().cpu().numpy())

    n_slots = weights.shape[0] if weights is not None else 0
    usage = (hits / hits.sum()).tolist() if hits is not None else []
    avg_w = (weights / n).tolist() if weights is not None else []

    # S8 槽间 cos 矩阵（跨样本平均）
    cos_mat = None
    if S8s:
        A = np.stack(S8s)                              # [N, slots, ds]
        A = A / (np.linalg.norm(A, axis=2, keepdims=True) + 1e-12)
        C = np.einsum("nsd,ntd->nst", A, A).mean(0)    # [slots, slots]
        cos_mat = [[round(float(x), 4) for x in row] for row in C]

    return {
        "n_slots": n_slots,
        "A_r_avg_weight": [round(float(x), 4) for x in avg_w],
        "A_r_argmax_usage": [round(float(x), 4) for x in usage],
        "uniform_usage": round(1.0 / n_slots, 4) if n_slots else None,
        "S8_slot_cos_matrix": cos_mat,
        "S8_offdiag_mean": (round(float((C.sum() - n_slots) / (n_slots * (n_slots - 1))), 4)
                            if cos_mat and n_slots > 1 else None),
    }


def contrast_grad_per_slot(eng, rows):
    """L_contrast 对每个槽相关参数的梯度范数。

    contrast_terms 作用在 slot_mean_norm(st[0]) / slot_mean_norm(st[-1])，
    即 S 的槽均值 —— 它对各槽的作用通过 S 的槽维传播。
    这里量两处最能反映"哪个槽被动到"的梯度：
      wv_slot[slot] 与 wq_slot[slot] / wk_slot[slot] 的梯度范数
    """
    from p5d3c10_run import contrast_terms, slot_mean_norm   # noqa: E402

    model = eng.model
    model.train()
    cell = model.sea_cells[0]
    params = [p for p in model.parameters() if p.requires_grad]

    # 建 queue
    queue = []
    for r in rows[:8]:
        ids = torch.tensor([eng.encode(r["prompt"]) + [2] + eng.encode(r["answer"]) + [2]],
                           device="cuda")
        with torch.no_grad():
            model(ids)
        st = cell._saved.get("states")
        if st is not None:
            queue.append((slot_mean_norm(st[0]).detach(), slot_mean_norm(st[-1]).detach()))

    for p in params:
        p.grad = None

    total = None
    for r in rows[:N_GRAD]:
        p_ = eng.encode(r["prompt"]) + [2]
        a_ = eng.encode(r["answer"]) + [2]
        ids = torch.tensor([p_ + a_], device="cuda")
        labels = torch.tensor([[-100] * len(p_) + a_], device="cuda")
        model(ids, labels)
        lc0, lc8, _ = contrast_terms(model, queue, 0.1, 0.3)
        term = 0.2 * lc0 + 0.1 * lc8
        total = term if total is None else total + term
    out = {}
    if total is not None:
        (total / N_GRAD).backward()
        for name in ("wv_slot", "wq_slot", "wk_slot"):
            t = getattr(cell, name, None)
            if t is None or t.grad is None:
                out[name] = None
                continue
            out[name] = [round(float(t.grad[i].norm()), 6) for i in range(t.shape[0])]
        if getattr(cell, "q_slot", None) is not None and cell.q_slot.grad is not None:
            out["q_slot"] = [round(float(cell.q_slot.grad[i].norm()), 6)
                             for i in range(cell.q_slot.shape[0])]
    for p in params:
        p.grad = None
    model.eval()
    return out


def init_state(ckpt_path):
    """从 ckpt 的 cfg 重建一个【未训练】模型，取各槽初始化范数。"""
    from sod_v1_config import SODConfig
    from sod_layer import SODModel

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    allowed = set(SODConfig.__dataclass_fields__)
    cfg = SODConfig(**{k: v for k, v in ck["cfg"].items() if k in allowed})
    torch.manual_seed(0)
    m = SODModel(cfg)                    # 随机初始化，与训练前同分布
    cell = m.sea_cells[0]
    return slot_norms(cell), {
        "d_model": cfg.d_model, "d_state": cfg.d_state, "slots": cfg.slots,
        "q_slot_init": getattr(cfg, "q_slot_init", "randn"),
        "q_slot_std": getattr(cfg, "q_slot_std", 0.02),
        "e_id_init": "randn * 0.02",
    }


def main():
    out = {"experiment": "V2.0 · 槽浪费诊断（纯推理，不训练）",
           "question": "1.0OC-lite 的 slot0/slot7 A_r 使用率仅 0.030（均匀 0.125），为什么",
           "cks": {}}

    for tag, path in CKS.items():
        if not os.path.exists(path):
            print("SKIP", path)
            continue
        print("==", tag, flush=True)
        eng = D.Engine(path)
        ini, cfg_info = init_state(path)
        trained = trained_stats(eng, D.load(os.path.join(RUNS, "simple_dev.jsonl")))
        cg = contrast_grad_per_slot(eng, D.load(os.path.join(RUNS, "simple_dev.jsonl")))

        out["cks"][tag] = {
            "ckpt": os.path.basename(path), "step": eng.step, "cfg": cfg_info,
            "1_init_norms_untrained": ini,
            "2_trained_A_r": trained,
            "3_contrast_grad_per_slot": cg,
        }
        print("   init e_id norms  :", ini["e_id"], flush=True)
        print("   init q_slot norms:", ini["q_slot"], flush=True)
        print("   trained usage    :", trained["A_r_argmax_usage"], flush=True)
        print("   trained A_r w    :", trained["A_r_avg_weight"], flush=True)
        print("   contrast wv_slot :", cg.get("wv_slot"), flush=True)

    # ---- 判读（以 1.0OC-lite 为主）
    key = "1.0oc_lite_d4800" if "1.0oc_lite_d4800" in out["cks"] else "1.0oc_lite_4800"
    c = out["cks"].get(key, {})
    verdict = {}
    if c:
        ini = c["1_init_norms_untrained"]
        tr = c["2_trained_A_r"]
        cg = c["3_contrast_grad_per_slot"]

        def spread(lst):
            if not lst:
                return None
            v = [float(x) for x in lst]
            mu = sum(v) / len(v)
            return round((max(v) - min(v)) / (mu + 1e-12), 4)

        e_spread = spread(ini.get("e_id"))
        q_spread = spread(ini.get("q_slot"))
        usage = tr["A_r_argmax_usage"]
        n_slots = tr["n_slots"]
        waste = [i for i, u in enumerate(usage) if u < 0.05]

        wv = cg.get("wv_slot")
        wv_spread = spread(wv) if wv else None

        init_uniform = bool(e_spread is not None and e_spread < 0.30
                            and q_spread is not None and q_spread < 0.30)
        grad_uniform = bool(wv_spread is not None and wv_spread < 0.50)

        if not init_uniform:
            cause = "INITIALIZATION"
            one = ("初始化范数不齐（e_id 变异系数 %.3f、q_slot %.3f > 0.30）-> "
                   "槽在起跑线就不等，是初始化问题" % (e_spread or -1, q_spread or -1))
        elif not grad_uniform:
            cause = "GRADIENT"
            one = ("初始化一致（e_id %.3f、q_slot %.3f < 0.30）但 L_contrast 对 wv_slot "
                   "各槽梯度不均（变异系数 %.3f > 0.50）-> 梯度问题，"
                   "L_contrast 未均匀作用到所有槽" % (e_spread, q_spread, wv_spread))
        else:
            cause = "OTHER"
            one = ("初始化和梯度都均匀（e_id %.3f、q_slot %.3f、wv_slot 梯度 %.3f），"
                   "槽浪费另有原因（可能是 A_r 的打分几何：q_slot 与 S8 槽间 cos 结构）"
                   % (e_spread, q_spread, wv_spread))

        verdict = {
            "wasted_slots": waste,
            "usage": usage,
            "init_spread": {"e_id_cv": e_spread, "q_slot_cv": q_spread,
                            "init_uniform": init_uniform},
            "contrast_grad_spread": {"wv_slot_cv": wv_spread,
                                     "grad_uniform": grad_uniform},
            "cause": cause, "one_line": one,
        }

    out["verdict"] = verdict
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("CAUSE:", verdict.get("cause"))
    print("ONE_LINE:", verdict.get("one_line"))
    print("written", OUT)


if __name__ == "__main__":
    main()
