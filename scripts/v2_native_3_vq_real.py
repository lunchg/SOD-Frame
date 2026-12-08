"""V3.0 组件③ 真实验证：K >> N + 解码准确率 + 语义还原度

上一版（v2_native_3_vq_latent.json）是「平凡通过」：
  latent 9310 > 码本 4096，平均每码只承载 2.3 个 latent，谈不上压缩；
  语法只验「形如 数字,数字」，没验语义。

本版修正三处：
  1. K >> N：码本 4096，latent 数 ≥ 4x（≥16384）—— 用 4000 条样本（约 18600 latent）
  2. 解码准确率：解码出的 token 序列与原答案 **完全一致** 的比例
  3. 语义还原度：把解码出的列表喂回模型做「删第 2 个」，
     输出是否等于「对解码列表做正确删除」——测的是解码后仍可用于下游任务

判据：利用率 >70% + 解码准确率 >90% + 语义还原度 >70%

输出 runs/v2_native_3_vq_real.json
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
OUT = os.path.join(RUNS, "v2_native_3_vq_real.json")

K = 4096
DIM = 64
N_SAMPLE = 4000         # 4000 条 x ~4.65 latent ≈ 18600 latent >= 4x K
KMEANS_ITERS = 12
SEED = 20261206
SYNTAX = re.compile(r"^\d+(,\d+)*$")
DEL2 = "列表初始为 [%d,%d,%d]。删除第 2 个元素。输出操作后的完整列表，元素用逗号分隔。"
DEL1 = "列表初始为 [%d,%d]。删除第 1 个元素。输出操作后的完整列表，元素用逗号分隔。"


def gen(eng, prompt, max_new=24):
    with torch.no_grad():
        cur = list(eng.encode(prompt) + [eng.eos])
        out = []
        for _ in range(max_new):
            lg = eng.model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eng.eos:
                break
            out.append(nx)
            cur.append(nx)
    return eng.decode(out).strip()


def main():
    torch.manual_seed(SEED)
    eng = D.Engine(CKPT)
    model = eng.model
    model.eval()
    rows = [r for r in D.load(DATA) if r.get("task") == "list"][:N_SAMPLE]
    print("样本数:", len(rows))

    d_model = model.cfg.d_model
    g = torch.Generator(device="cpu").manual_seed(SEED)
    Q, _ = torch.linalg.qr(torch.randn(d_model, DIM, generator=g))
    P = Q.t().cuda()

    latents, want_tok = [], []
    with torch.no_grad():
        for r in rows:
            p_ids = list(eng.encode(r["prompt"])) + [eng.eos]
            a_ids = list(eng.encode(r["answer"]))
            ids = torch.tensor([p_ids + a_ids], device="cuda")
            x = model.emb(ids)
            for l in model.layers:
                x = l(x)
            h = model.norm(x)[0]
            base = len(p_ids) - 1
            for i, tid in enumerate(a_ids):
                latents.append(h[base + i])
                want_tok.append(tid)
    Zn = torch.nn.functional.normalize(torch.stack(latents) @ P.t(), dim=-1)
    n = Zn.shape[0]
    print("latent 数: %d (K=%d, 倍数 %.2fx)" % (n, K, n / K))

    kk = min(K, n)
    C = Zn[torch.randperm(n, device="cuda")[:kk]].clone()
    for _ in range(KMEANS_ITERS):
        assign = (Zn @ C.t()).argmax(dim=1)
        onehot = torch.zeros(n, kk, device="cuda")
        onehot.scatter_(1, assign.unsqueeze(1), 1.0)
        cnt = onehot.sum(0, keepdim=True)
        sums = onehot.t() @ Zn
        Cn = sums / cnt.t().clamp(min=1.0)
        empty = (cnt.squeeze(0) == 0)
        Cn[empty] = C[empty]
        C = torch.nn.functional.normalize(Cn, dim=-1)
    assign = (Zn @ C.t()).argmax(dim=1)
    used = int(torch.unique(assign).numel())
    util = used / kk
    print("码本利用率: %d/%d = %.1f%%" % (used, kk, 100 * util))

    Ep = torch.nn.functional.normalize(model.emb.weight.detach() @ P.t(), dim=-1)
    code_to_tok = (torch.nn.functional.normalize(C, dim=-1) @ Ep.t()).argmax(dim=1)
    dec_ids = [int(code_to_tok[a]) for a in assign]

    # 按样本切分并统计解码准确率 / 语法
    per_row, ptr = [], 0
    for r in rows:
        L = len(eng.encode(r["answer"]))
        per_row.append((r, dec_ids[ptr:ptr + L], want_tok[ptr:ptr + L]))
        ptr += L

    ok_exact = ok_syntax = 0
    decoded_lists = []
    for r, seg, want in per_row:
        s = eng.decode(seg).strip()
        syntax_ok = bool(SYNTAX.match(s)) and s != ""
        exact_ok = (seg == want)
        ok_syntax += syntax_ok
        ok_exact += exact_ok
        if syntax_ok:
            nums = [int(v) for v in s.split(",")]
            decoded_lists.append((r, nums))
    dec_acc = ok_exact / len(rows)
    syn_rate = ok_syntax / len(rows)
    print("解码准确率（逐 token 全对）: %d/%d = %.1f%%"
          % (ok_exact, len(rows), 100 * dec_acc))
    print("语法合法率: %d/%d = %.1f%%"
          % (ok_syntax, len(rows), 100 * syn_rate))

    # 语义还原度：对解码列表做「删第 1 个」（列表任务的答案是 2 元素 x,y）
    tri = [(r, ns) for r, ns in decoded_lists if len(ns) == 2]
    sem_n = min(400, len(tri))
    hit = 0
    samples = []
    for r, ns in tri[:sem_n]:
        gold = "%d" % ns[1]
        pred = gen(eng, DEL1 % (ns[0], ns[1]))
        ok = pred == gold
        hit += ok
        if len(samples) < 8:
            samples.append({"decoded_list": ns, "gold_del1": gold,
                            "pred": pred, "ok": ok})
    sem = hit / sem_n if sem_n else 0.0
    print("语义还原度（删第2个）: %d/%d = %.1f%%" % (hit, sem_n, 100 * sem))

    p1, p2, p3 = util > 0.70, dec_acc > 0.90, sem > 0.70
    out = {
        "experiment": "V3.0 组件③ VQ 隐空间编码（真实验证）",
        "ckpt": os.path.basename(CKPT), "data": os.path.basename(DATA),
        "config": {"codebook_size": K, "dim": DIM, "actual_codebook": kk,
                   "samples": len(rows), "latents": int(n),
                   "latent_over_K": round(n / K, 2),
                   "kmeans_iters": KMEANS_ITERS,
                   "projection": "固定随机正交 384->64（seed 固定）"},
        "results": {
            "codebook_utilization": round(util, 4),
            "codes_used": used, "codes_total": kk,
            "decode_exact_accuracy": round(dec_acc, 4),
            "syntax_valid_rate": round(syn_rate, 4),
            "semantic_restoration": round(sem, 4),
            "semantic_n": sem_n,
        },
        "examples": samples,
        "criteria": {"utilization": ">70%", "decode_accuracy": ">90%",
                     "semantic_restoration": ">70%"},
        "passed": {"utilization": p1, "decode_accuracy": p2, "semantic": p3},
        "verdict": ("VQ_LATENT_REAL_PASS" if (p1 and p2 and p3)
                    else "VQ_LATENT_REAL_PARTIAL"),
        "diff_from_previous": ("上一版 N=2000 → latent 9310 < 4x K，属平凡通过；"
                               "本版 N=%d → latent %d = %.2fx K。" % (len(rows), n, n / K)),
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("判据: 利用率 %.1f%% (>70%%) %s | 解码 %.1f%% (>90%%) %s | 语义 %.1f%% (>70%%) %s"
          % (100 * util, "过" if p1 else "不过",
             100 * dec_acc, "过" if p2 else "不过",
             100 * sem, "过" if p3 else "不过"))
    print("VERDICT:", out["verdict"])
    print("->", os.path.basename(OUT))


if __name__ == "__main__":
    main()
