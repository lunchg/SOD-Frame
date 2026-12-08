"""V3.0 组件③：隐空间 VQ 编码（不训练，只前向）

做法：
  1. 用已训好的列表模型（P0.12, 3 模板列表）对列表任务数据做前向，
     取**答案位置**的隐藏状态 h（d_model=384）；
  2. 用固定随机正交投影把 384 -> 64 维（不训练，种子固定）；
  3. 在 64 维上做 k-means（4096 个码本向量 x 64 维）—— 这是「编码」步骤，不是训练 LM；
  4. 量化：每个 latent 取最近码本向量；
  5. 解码：码本向量 -> 最近 token embedding（投影后）-> token id，拼成字符串；
  6. 报：码本利用率、语法错误率（解码串是否形如 ^\\d+(,\\d+)*$）。

判据：码本利用率 >70%，语法错误率 <5%

输出 runs/v2_native_3_vq_latent.json
"""
from __future__ import annotations

import json
import os
import re
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_12_list_minimal_last.pt")
DATA = os.path.join(RUNS, "simple_train_asls.jsonl")
OUT = os.path.join(RUNS, "v2_native_3_vq_latent.json")

K = 4096            # 码本大小
DIM = 64            # 码本维度
N_SAMPLE = 2000     # 样本数
KMEANS_ITERS = 12
SEED = 20261206
SYNTAX = re.compile(r"^\d+(,\d+)*$")


def main():
    torch.manual_seed(SEED)
    if not os.path.exists(CKPT):
        raise SystemExit("missing %s" % CKPT)
    eng = D.Engine(CKPT)
    model = eng.model
    model.eval()

    rows = [r for r in D.load(DATA) if r.get("task") == "list"][:N_SAMPLE]
    print("样本数:", len(rows))

    d_model = model.cfg.d_model
    # 固定随机正交投影 384 -> 64
    g = torch.Generator(device="cpu").manual_seed(SEED)
    P = torch.randn(d_model, DIM, generator=g)
    Q, _ = torch.linalg.qr(P)          # 384x64 正交列
    P = Q.t().cuda()                   # [64, 384]

    # ---- 收集答案位置的隐藏状态 ----
    latents = []
    want_tokens = []
    with torch.no_grad():
        for r in rows:
            p_ids = list(eng.encode(r["prompt"])) + [eng.eos]
            a_ids = list(eng.encode(r["answer"]))
            ids = torch.tensor([p_ids + a_ids], device="cuda")
            x = model.emb(ids)
            for l in model.layers:
                x = l(x)
            h = model.norm(x)[0]                      # [L, d_model]
            base = len(p_ids) - 1
            for i, tid in enumerate(a_ids):
                latents.append(h[base + i])
                want_tokens.append(tid)
    H = torch.stack(latents)                          # [N, d_model]
    Z = H @ P.t()                                     # [N, 64]
    Zn = torch.nn.functional.normalize(Z, dim=-1)
    print("latent 数:", Z.shape)

    # ---- k-means（球面，余弦）----
    n = Z.shape[0]
    kk = min(K, n)
    idx = torch.randperm(n, device="cuda")[:kk]
    C = Zn[idx].clone()                               # [kk, 64]
    for it in range(KMEANS_ITERS):
        sim = Zn @ C.t()                              # [N, kk]
        assign = sim.argmax(dim=1)
        # 向量化的均值更新（避免 4096 次 python 循环）
        onehot = torch.zeros(n, kk, device="cuda")
        onehot.scatter_(1, assign.unsqueeze(1), 1.0)
        cnt = onehot.sum(0, keepdim=True)             # [1, kk]
        sums = onehot.t() @ Zn                        # [kk, 64]
        Cn_new = sums / cnt.t().clamp(min=1.0)
        empty = (cnt.squeeze(0) == 0)
        Cn_new[empty] = C[empty]                      # 空簇保持原样
        C = torch.nn.functional.normalize(Cn_new, dim=-1)
    sim = Zn @ C.t()
    assign = sim.argmax(dim=1)
    used = int(torch.unique(assign).numel())
    util = used / kk
    print("码本利用率: %d/%d = %.1f%%" % (used, kk, 100 * util))

    # ---- 解码：码本向量 -> 最近 token embedding ----
    E = model.emb.weight.detach()                     # [V, d_model]
    Ep = torch.nn.functional.normalize(E @ P.t(), dim=-1)   # [V, 64]
    Cn = torch.nn.functional.normalize(C, dim=-1)
    code_to_tok = (Cn @ Ep.t()).argmax(dim=1)         # [kk]

    decoded_ids = [int(code_to_tok[a]) for a in assign]
    eos = eng.eos
    # 按样本长度切分
    per_row, ptr = [], 0
    for r in rows:
        L = len(eng.encode(r["answer"]))
        seg = decoded_ids[ptr:ptr + L]
        ptr += L
        per_row.append(seg)

    bad = 0
    examples = []
    for r, seg in zip(rows, per_row):
        s = eng.decode([t for t in seg if t != eos]).strip()
        ok = bool(SYNTAX.match(s)) and s != ""
        if not ok:
            bad += 1
        if len(examples) < 12:
            examples.append({"gold": r["answer"], "decoded": s,
                             "syntax_ok": ok,
                             "codes": [int(a) for a in
                                       assign[:0]]})
    err_rate = bad / len(rows)
    print("语法错误率: %d/%d = %.1f%%" % (bad, len(rows), 100 * err_rate))

    # 每个样本用到的码数量（压缩率参考）
    codes_per_row = len(assign) / len(rows)

    p1 = util > 0.70
    p2 = err_rate < 0.05
    out = {
        "experiment": "V3.0 组件③ 隐空间 VQ 编码（不训练）",
        "ckpt": os.path.basename(CKPT),
        "data": os.path.basename(DATA),
        "config": {"codebook_size": K, "dim": DIM, "actual_codebook": kk,
                   "samples": len(rows), "latents": int(n),
                   "projection": "固定随机正交 384->64（seed 固定，不训练）",
                   "kmeans_iters": KMEANS_ITERS,
                   "metric": "余弦最近邻",
                   "codes_per_sample": round(codes_per_row, 2)},
        "results": {
            "codebook_utilization": round(util, 4),
            "codes_used": used, "codes_total": kk,
            "syntax_error_rate": round(err_rate, 4),
            "syntax_bad": bad, "syntax_n": len(rows),
        },
        "examples": examples,
        "criteria": {"utilization": ">70%", "syntax_error": "<5%"},
        "verdict": ("VQ_LATENT_OK" if (p1 and p2) else
                    ("UTIL_LOW" if not p1 else "SYNTAX_BAD")),
        "passed": {"utilization": p1, "syntax": p2},
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("判据: 利用率 %.1f%% (>70%%) -> %s | 语法错误 %.1f%% (<5%%) -> %s"
          % (100 * util, "过" if p1 else "不过",
             100 * err_rate, "过" if p2 else "不过"))
    for e in examples[:6]:
        print("  gold=%-10s decoded=%-12r syntax_ok=%s"
              % (e["gold"], e["decoded"], e["syntax_ok"]))
    print("VERDICT:", out["verdict"])
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
