"""V2.0 · 1.0OC-lite 读出稀释的四项诊断（纯推理，不训练）。

背景：1.0OC-lite 4800 步 probe 0.555（历史最佳）但 swap 4/10（历史最差）。
"编码信息"与"读出依赖"是两个独立维度。要找出读出为什么被稀释。

四项（按用户给的权重）：
  A（最可能）A_r softmax 太平：报 A_r 熵（0.5OC vs 1.0OC-lite）+ 逐槽使用率
              判据：熵从 ~1.2 升到 >1.35（接近 ln(slots)）说明选槽确定性下降
  B（次可能）write_hidden 过宽导致 token attention 过尖：报 att_tok_ent + tok_rank
              判据：att_tok_ent 从 ~1.5 降到 <0.8 说明写入过尖；tok_rank 降低说明多样性下降
  C（辅助）L_state 主导加剧：报三项梯度范数
              判据：1.0OC-lite >20 倍（0.5OC 是 12.4 倍）
  D（辅助）过拟合：报 train CE vs val CE
              判据：val-train 差从 0.2 升到 0.4+

写 runs/v2_10oc_diagnosis.json。
usage: python v2_10oc_diagnosis.py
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

OUT = os.path.join(RUNS, "v2_10oc_diagnosis.json")

# 对照组：0.5OC 4800 步（LR 2e-5，这是被公认为平衡最好的点）
CKPTS = {
    "0.5oc_4800": {
        "path": os.path.join(RUNS, "v2_05oc_lr2e5_4800_last.pt"),
        "swap": 7, "probe": 0.490, "params_M": 27.06,
    },
    "1.0oc_lite_4800": {
        "path": os.path.join(RUNS, "v2_10oc_4800_last.pt"),
        "swap": 4, "probe": 0.555, "params_M": 60.95,
    },
}

N_SAMPLES = 40          # 诊断用的 dev 条数
N_GRAD = 6              # 梯度归因条数


# ---------------------------------------------------------------- A) A_r
def a_r_stats(eng, rows, n=N_SAMPLES):
    """A_r 熵（跨所有位置、所有 cell 平均）+ 逐槽使用率 + 答案位置的熵。"""
    ents, ents_ans = [], []
    slot_hits = None
    with torch.no_grad():
        for r in rows[:n]:
            a_ids = eng.encode(r["answer"]) + [2]
            p_ids = eng.encode(r["prompt"]) + [2]
            ids = torch.tensor([p_ids + a_ids], device="cuda")
            eng.model(ids)
            for c in eng.model.sea_cells:
                Ar = c._saved.get("A_r")
                if Ar is None:
                    continue
                A = Ar[0]                                   # [T, slots]
                p = A.clamp_min(1e-30)
                ents.append(float((-(p * p.log()).sum(-1)).mean()))
                n_ans = len(a_ids)
                pa = A[-n_ans:, :]
                pp = pa.clamp_min(1e-30)
                ents_ans.append(float((-(pp * pp.log()).sum(-1)).mean()))
                hits = torch.bincount(A.argmax(-1).cpu(), minlength=A.shape[-1]).float()
                slot_hits = hits if slot_hits is None else slot_hits + hits
    usage = (slot_hits / slot_hits.sum()).tolist() if slot_hits is not None else []
    n_slots = len(usage)
    return {
        "A_r_entropy_mean": round(float(np.mean(ents)), 4),
        "A_r_entropy_answer_positions": round(float(np.mean(ents_ans)), 4),
        "uniform_entropy_ln_slots": round(float(np.log(n_slots)), 4) if n_slots else None,
        "entropy_norm": (round(float(np.mean(ents)) / float(np.log(n_slots)), 4)
                         if n_slots > 1 else None),
        "slot_usage": [round(float(x), 4) for x in usage],
        "slot_usage_min": round(float(min(usage)), 4) if usage else None,
        "slot_usage_uniform": round(1.0 / n_slots, 4) if n_slots else None,
        "slots_wasted_lt_0_05": [i for i, u in enumerate(usage) if u < 0.05],
    }


# ---------------------------------------------------------------- B) write
def write_stats(eng, rows, n=N_SAMPLES):
    """写入端 token attention 熵 + tok 有效秩。"""
    ents, ranks, tok_rank_vals = [], [], []
    with torch.no_grad():
        for i, r in enumerate(rows[:n]):
            a_ids = eng.encode(r["answer"]) + [2]
            p_ids = eng.encode(r["prompt"]) + [2]
            ids = torch.tensor([p_ids + a_ids], device="cuda")
            c = eng.model.sea_cells[0]
            c.diag = True
            try:
                eng.model(ids)
                ents.append(float(c._saved["att_tok_ent"]))
            finally:
                c.diag = False
            tk = c._saved.get("tok")
            if tk is not None:
                t = tk[0] if tk.dim() == 3 else tk
                sv = np.linalg.svd(t.float().cpu().numpy(), compute_uv=False)
                if sv[0] > 0:
                    ranks.append(int((sv > 0.01 * sv[0]).sum()))
                    tok_rank_vals.append(float(sv[1] / sv[0]) if len(sv) > 1 else 0.0)
    tlen = float(np.mean([len(eng.encode(r["prompt"])) + len(eng.encode(r["answer"]))
                          for r in rows[:n]]))
    return {
        "att_tok_entropy_mean": round(float(np.mean(ents)), 4),
        "att_tok_entropy_norm": round(float(np.mean(ents)) / float(np.log(max(2, tlen))), 4),
        "avg_seq_len": round(tlen, 1),
        "tok_rank_mean": round(float(np.mean(ranks)), 2) if ranks else None,
        "tok_sigma2_over_1": round(float(np.mean(tok_rank_vals)), 4) if tok_rank_vals else None,
    }


# ---------------------------------------------------------------- C) 梯度
def grad_conflict(eng, rows, lam_state=0.2, lam_ar=0.05, w_s0=0.2, w_s8=0.1):
    from p5d3c10_run import contrast_terms, slot_mean_norm   # noqa: E402
    model = eng.model
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]

    def zero():
        for p in params:
            p.grad = None

    def collect():
        return float(sum(float((p.grad.detach() ** 2).sum())
                         for p in params if p.grad is not None)) ** 0.5

    out = {}
    queue = []
    for r in rows[:N_GRAD * 4]:
        ids = torch.tensor([eng.encode(r["prompt"]) + [2] + eng.encode(r["answer"]) + [2]],
                           device="cuda")
        with torch.no_grad():
            model(ids)
        st = model.sea_cells[0]._saved.get("states")
        if st is not None:
            queue.append((slot_mean_norm(st[0]).detach(), slot_mean_norm(st[-1]).detach()))
    queue = queue[-8:]

    # L_state
    zero()
    tot, cnt = 0.0, 0
    for r in rows[:N_GRAD]:
        p_ = eng.encode(r["prompt"]) + [2]
        a_ = eng.encode(r["answer"]) + [2]
        ids = torch.tensor([p_ + a_], device="cuda")
        labels = torch.tensor([[-100] * len(p_) + a_], device="cuda")
        model(ids, labels)
        tgt = labels[0][labels[0] != -100]
        for c in model.sea_cells:
            if getattr(c, "w_lm_state", None) is None:
                continue
            rs = c._saved["S"].mean(dim=1)
            lg = c.w_lm_state(rs)[0]
            tot = tot + F.cross_entropy(lg.unsqueeze(0).expand(tgt.numel(), -1), tgt)
        cnt += 1
    if cnt:
        (lam_state * tot / cnt).backward()
        out["L_state"] = round(collect(), 4)

    # L_contrast
    zero()
    lc = None
    for r in rows[:N_GRAD]:
        p_ = eng.encode(r["prompt"]) + [2]
        a_ = eng.encode(r["answer"]) + [2]
        ids = torch.tensor([p_ + a_], device="cuda")
        labels = torch.tensor([[-100] * len(p_) + a_], device="cuda")
        model(ids, labels)
        l0, l8, _ = contrast_terms(model, queue, 0.1, 0.3)
        t = w_s0 * l0 + w_s8 * l8
        lc = t if lc is None else lc + t
    if lc is not None:
        (lc / N_GRAD).backward()
        out["L_contrast"] = round(collect(), 4)

    # L_ar
    zero()
    la = None
    for r in rows[:N_GRAD]:
        p_ = eng.encode(r["prompt"]) + [2]
        a_ = eng.encode(r["answer"]) + [2]
        n_ans = len(a_)
        ids = torch.tensor([p_ + a_], device="cuda")
        labels = torch.tensor([[-100] * len(p_) + a_], device="cuda")
        model(ids, labels)
        terms = []
        for c in model.sea_cells:
            lg = c._saved.get("A_r_logits")
            if lg is None:
                continue
            pa = torch.softmax(lg[0, -n_ans:, :], dim=-1)
            ent = -(pa.clamp_min(1e-30).log() * pa).sum(-1).mean()
            terms.append(torch.clamp(ent - 0.5 * float(np.log(lg.shape[-1])), min=0.0))
        if terms:
            t = sum(terms) / len(terms)
            la = t if la is None else la + t
    if la is not None:
        (lam_ar * la / N_GRAD).backward()
        out["L_ar"] = round(collect(), 4)

    zero()
    model.eval()
    keys = ["L_state", "L_contrast", "L_ar"]
    vals = {k: out[k] for k in keys if out.get(k)}
    out["max_over_min"] = (round(max(vals.values()) / min(vals.values()), 2)
                           if len(vals) > 1 and min(vals.values()) > 0 else None)
    out["dominant"] = max(vals, key=lambda k: vals[k]) if vals else None
    return out


# ---------------------------------------------------------------- D) 过拟合
def ce_split(eng, train_rows, dev_rows, n=40):
    """train CE vs dev(val) CE，同一条数、同长度口径。"""
    from sod_v1_vocab import encode as enc

    def run(rows):
        toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                              encoding="utf-8"))["tokens"]
        stoi = {t: i for i, t in enumerate(toks)}
        s = 0.0
        cnt = 0
        with torch.no_grad():
            for r in rows[:n]:
                p = [stoi.get(c, 1) for c in r["prompt"]] + [2]
                a = [stoi.get(c, 1) for c in r["answer"]] + [2]
                ids = torch.tensor([p + a], device="cuda")
                labels = torch.tensor([[-100] * len(p) + a], device="cuda")
                loss, _ = eng.model(ids, labels)
                s += float(loss)
                cnt += 1
        return s / max(1, cnt)

    tr = run(train_rows)
    va = run(dev_rows)
    return {"train_ce": round(tr, 4), "val_ce": round(va, 4),
            "val_minus_train": round(va - tr, 4)}


def main():
    train_rows = D.load(os.path.join(RUNS, "simple_train.jsonl"))
    dev_rows = D.load(os.path.join(RUNS, "simple_dev.jsonl"))

    out = {"experiment": "V2.0 · 1.0OC-lite 读出稀释四项诊断（纯推理，不训练）",
           "question": "为什么 1.0OC-lite probe 0.555（历史最佳）但 swap 4/10（历史最差）",
           "ckpts": {}}

    for tag, meta in CKPTS.items():
        path = meta["path"]
        if not os.path.exists(path):
            print("SKIP missing", path)
            continue
        print("== %s (%s)" % (tag, os.path.basename(path)), flush=True)
        eng = D.Engine(path)

        a = a_r_stats(eng, dev_rows)
        print("   A: A_r ent %.4f (norm %.4f, uniform %.4f) | usage %s | wasted %s"
              % (a["A_r_entropy_mean"], a["entropy_norm"], a["uniform_entropy_ln_slots"],
                 a["slot_usage"], a["slots_wasted_lt_0_05"]), flush=True)

        b = write_stats(eng, dev_rows)
        print("   B: att_tok_ent %.4f (norm %.4f) | tok_rank %s | tok_s2s1 %s"
              % (b["att_tok_entropy_mean"], b["att_tok_entropy_norm"],
                 b["tok_rank_mean"], b["tok_sigma2_over_1"]), flush=True)

        c = grad_conflict(eng, dev_rows)
        print("   C: %s" % json.dumps(c, ensure_ascii=False), flush=True)

        d = ce_split(eng, train_rows, dev_rows)
        print("   D: train %.4f | val %.4f | gap %+.4f"
              % (d["train_ce"], d["val_ce"], d["val_minus_train"]), flush=True)

        out["ckpts"][tag] = {"ckpt": os.path.basename(path), "step": eng.step,
                             "params_M": meta["params_M"], "swap": meta["swap"],
                             "probe": meta["probe"],
                             "A_a_r": a, "B_write": b, "C_grad": c, "D_overfit": d}

    # ---- 对比与判定
    a5 = out["ckpts"].get("0.5oc_4800", {})
    a10 = out["ckpts"].get("1.0oc_lite_4800", {})
    cmp = {}
    verdicts = {}

    if a5 and a10:
        def dlt(key, sub):
            v5 = a5.get(key, {}).get(sub)
            v10 = a10.get(key, {}).get(sub)
            if v5 is None or v10 is None:
                return None
            return round(v10 - v5, 4)

        cmp = {
            "A_r_entropy": {"0.5oc": a5["A_a_r"]["A_r_entropy_mean"],
                            "1.0oc": a10["A_a_r"]["A_r_entropy_mean"],
                            "delta": dlt("A_a_r", "A_r_entropy_mean"),
                            "0.5oc_norm": a5["A_a_r"]["entropy_norm"],
                            "1.0oc_norm": a10["A_a_r"]["entropy_norm"]},
            "slot_wasted": {"0.5oc": a5["A_a_r"]["slots_wasted_lt_0_05"],
                            "1.0oc": a10["A_a_r"]["slots_wasted_lt_0_05"]},
            "att_tok_entropy": {"0.5oc": a5["B_write"]["att_tok_entropy_mean"],
                                "1.0oc": a10["B_write"]["att_tok_entropy_mean"],
                                "delta": dlt("B_write", "att_tok_entropy_mean")},
            "tok_rank": {"0.5oc": a5["B_write"]["tok_rank_mean"],
                         "1.0oc": a10["B_write"]["tok_rank_mean"],
                         "delta": dlt("B_write", "tok_rank_mean")},
            "grad_max_over_min": {"0.5oc": a5["C_grad"]["max_over_min"],
                                  "1.0oc": a10["C_grad"]["max_over_min"]},
            "val_minus_train": {"0.5oc": a5["D_overfit"]["val_minus_train"],
                                "1.0oc": a10["D_overfit"]["val_minus_train"],
                                "delta": round(a10["D_overfit"]["val_minus_train"]
                                               - a5["D_overfit"]["val_minus_train"], 4)},
        }

        # A: 熵上升 >0.15 或 norm 上升 >0.07（ln(6)->ln(8) 本身会抬底，用 norm 更公平）
        e5 = a5["A_a_r"]["A_r_entropy_mean"]
        e10 = a10["A_a_r"]["A_r_entropy_mean"]
        n5 = a5["A_a_r"]["entropy_norm"] or 0.0
        n10 = a10["A_a_r"]["entropy_norm"] or 0.0
        verdicts["A"] = {
            "triggered": bool((e10 - e5 > 0.15) or (n10 - n5 > 0.07)),
            "evidence": ("A_r 熵 %.4f -> %.4f（Δ%.4f）；归一化熵 %.4f -> %.4f（Δ%.4f）；"
                         "1.0OC 浪费槽 %s"
                         % (e5, e10, e10 - e5, n5, n10, n10 - n5,
                            a10["A_a_r"]["slots_wasted_lt_0_05"])),
        }
        # B: att_tok_ent 下降 >0.3（更尖）或 tok_rank 明显下降
        t5 = a5["B_write"]["att_tok_entropy_mean"]
        t10 = a10["B_write"]["att_tok_entropy_mean"]
        r5 = a5["B_write"]["tok_rank_mean"]
        r10 = a10["B_write"]["tok_rank_mean"]
        verdicts["B"] = {
            "triggered": bool((t5 - t10 > 0.30) or (r5 is not None and r10 is not None
                                                   and r10 < r5 * 0.8)),
            "evidence": ("att_tok_ent %.4f -> %.4f（Δ%.4f）；tok_rank %s -> %s"
                         % (t5, t10, t10 - t5, r5, r10)),
        }
        # C: 1.0OC > 20 倍且比 0.5OC 更高
        g5 = a5["C_grad"]["max_over_min"]
        g10 = a10["C_grad"]["max_over_min"]
        verdicts["C"] = {
            "triggered": bool(g10 and g10 > 20 and g5 and g10 > g5),
            "evidence": "梯度 max/min %.2f -> %.2f（判据 >20 且上升）" % (g5, g10),
        }
        # D: val-train 差从 0.2 涨到 0.4+
        d5 = a5["D_overfit"]["val_minus_train"]
        d10 = a10["D_overfit"]["val_minus_train"]
        verdicts["D"] = {
            "triggered": bool(d10 > 0.40 and d10 > d5),
            "evidence": "val-train %.4f -> %.4f（判据 >0.40 且上升）" % (d5, d10),
        }

    fired = [k for k in ("A", "B", "C", "D") if verdicts.get(k, {}).get("triggered")]
    if "A" in fired or "B" in fired:
        path = 1
        cause = "A" if "A" in fired else "B"
        one_line = ("主因 %s（%s）。按用户路径 1：回 0.5OC 做读出消融"
                    "（A_r 温度 / write_hidden 宽度 / slots 6 vs 8），"
                    "找「编码-依赖平衡」最优读出结构，不扩 1.0OC"
                    % (cause, verdicts[cause]["evidence"]))
    elif "C" in fired or "D" in fired:
        path = 2
        cause = "C" if "C" in fired else "D"
        one_line = ("主因 %s（%s）。按用户路径 2：1.0OC-lite 降 λ_state 到 0.1"
                    "或加 dropout，重跑 500 步验证，不直接跑 4800"
                    % (cause, verdicts[cause]["evidence"]))
    else:
        path = 0
        cause = "NONE"
        one_line = ("A/B/C/D 都不显著 -> 记录「容量放大 2.25 倍但读出依赖下降，原因不明」，"
                    "回 0.5OC 作为当前最优基线，暂停 1.0OC 扩增，先做 V2.0 读出重设计")

    out["comparison"] = cmp
    out["verdicts"] = verdicts
    out["sum_fired"] = fired
    out["primary_cause"] = cause
    out["next_path"] = path
    out["one_line"] = one_line

    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("触发项:", fired)
    print("主因:", cause, "| 路径:", path)
    print("ONE_LINE:", one_line)
    print("written", OUT)


if __name__ == "__main__":
    main()
