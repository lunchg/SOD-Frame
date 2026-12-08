"""P0.71 分层量化表：格式 × 部位，一次定死 attention 能否靠量化降下来。

为什么需要这张表：
  已知「FFN 单独 int4 = 100%」（v2_p0_63_int4.json 的 "int4 FFN only"），
  但 FFN 压到 int4 后 attention 反而从 33% 涨到 67%（bit 口径，见 v2_p0_71_bitbudget.json）。
  与此同时 attention 单独量化的格子从来没测过。

每格都报两个数：
  acc        —— 相对 fp16 基线的 exact-match 掉多少 pp
  attn_pct   —— attention 在总 bit 预算里的占比（这才是「原生主干建没建成」的真判据）

量化实现（per-group64，对称 / 幂次）：
  int4  : 每 64 个权重一组，组内 max|w| 定 scale，w -> round(w/s).clamp(-8,7) * s
  e3m0  : 4 bit 纯幂次（1 符号 + 3 指数，无尾数、无零），w -> sign(w)*2^round(log2|w|/step)
          按组取指数基准，是 int4 的浮点兜底格式
  fp16  : 不动

判据（预先写死，不事后改）：
  - 某格 acc 掉 <2pp  → 该部位可量化
  - attn_pct 仍 >50%  → 光靠量化救不了原生主干，必须动结构（GQA / 低秩 QKV）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL                    # noqa: E402

GROUP = 64
CKPT = os.path.join(RUNS, "v2_native0b_base4k_last.pt")   # 默认；可用 --ckpt 覆盖
OUT_SUFFIX = "base4k"
TRAIN_JSONL = os.path.join(RUNS, "simple_train_asls.jsonl")
N_EVAL = 120
MAX_NEW = 8


# ------------------------------------------------------------------ 量化算子
def int4_group(w: torch.Tensor, group: int = GROUP):
    """per-group 对称 int4（值域 -8..7）。返回 (反量化权重, 每权重 bit 数)。"""
    flat = w.reshape(-1)
    n = flat.numel()
    pad = (-n) % group
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    g = flat.view(-1, group)
    scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0
    q = torch.round(g / scale).clamp(-8, 7)
    deq = (q * scale).reshape(-1)[:n]
    return deq.reshape(w.shape), 4.0


def e3m0_group(w: torch.Tensor, group: int = GROUP):
    """per-group e3m0：4 bit 纯幂次（无尾数、无零）——int4 的浮点兜底格式。

    每组取基准指数 e0 = floor(log2(max|g|))，可表示 {±2^(e0-8) … ±2^e0}，共 16 个值。
    对每个权重取其最近的 2 的幂次（相对 e0，指数截到 [-8, 0]）。
    """
    flat = w.reshape(-1)
    n = flat.numel()
    pad = (-n) % group
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    g = flat.view(-1, group)
    amax = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    e0 = torch.floor(torch.log2(amax))                       # 每组基准指数
    sign = torch.sign(g)
    mag = g.abs().clamp_min(torch.finfo(g.dtype).tiny)
    rel = torch.log2(mag) - e0                                # 相对 e0 的指数
    rel = torch.round(rel).clamp(-8, 0)                       # 3 bit 指数，无零级别
    deq = sign * torch.pow(2.0, e0 + rel)
    deq = deq.reshape(-1)[:n]
    return deq.reshape(w.shape), 4.0


QUANT = {"fp16": None, "int4": int4_group, "e3m0": e3m0_group}


# ------------------------------------------------------------------ 模型
def load_engine():
    from types import SimpleNamespace
    blob = torch.load(CKPT, map_location="cuda", weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    model = SL.SODModel(cfg).cuda()
    model.load_state_dict(blob["model"], strict=False)
    model.eval()
    return model, cfg, blob.get("step")


def parts_of(model):
    """把参数按部位分组：attention / ffn / sea / other(emb, norm, head)。"""
    attn, ffn, sea, other = [], [], [], []
    attn_ids = set()
    for l in model.layers:
        for p in l.att.parameters():
            attn.append(p); attn_ids.add(id(p))
    ffn_ids = set()
    for l in model.layers:
        if l.ffn is not None:
            for p in l.ffn.parameters():
                ffn.append(p); ffn_ids.add(id(p))
    for c in model.sea_cells:
        for p in c.parameters():
            sea.append(p)
    used = attn_ids | ffn_ids | {id(p) for p in sea}
    for p in model.parameters():
        if id(p) not in used:
            other.append(p)
    return {"attn": attn, "ffn": ffn, "sea": sea, "other": other}


def apply_quant(model, spec):
    """spec: {"attn": "int4"/"e3m0"/"fp16", "ffn": ..., "sea": ..., "other": ...}"""
    parts = parts_of(model)
    stats = {}
    for part, fmt in spec.items():
        fn = QUANT.get(fmt)
        tensors = parts.get(part, [])
        nb, nbits = 0, 0.0
        with torch.no_grad():
            for p in tensors:
                nb += p.numel()
                if fn is not None and p.dim() >= 2:
                    deq, b = fn(p.data)
                    p.data.copy_(deq)
                    nbits += p.numel() * b
                else:
                    # 1 维参数（bias/norm/scale）不量化
                    nbits += p.numel() * 16.0
        stats[part] = {"params": nb, "bits": nbits}
    return stats


def bit_report(stats):
    """总 bit 预算 + attention 占比。"""
    tot_bits = sum(v["bits"] for v in stats.values())
    attn_bits = stats.get("attn", {}).get("bits", 0.0)
    return {
        "total_MB": round(tot_bits / 8 / 1e6, 2),
        "attn_MB": round(attn_bits / 8 / 1e6, 2),
        "attn_pct": round(100.0 * attn_bits / tot_bits, 1) if tot_bits else 0.0,
        "detail": {k: {"params_M": round(v["params"] / 1e6, 3),
                       "MB": round(v["bits"] / 8 / 1e6, 3)}
                   for k, v in stats.items()},
    }


# ------------------------------------------------------------------ 评测
def build_eval_set(tokens, stoi, n=N_EVAL):
    rows = [json.loads(l) for l in open(TRAIN_JSONL, encoding="utf-8")]
    # 只取 add（这个 ckpt 唯一学到一点的任务），按 tmpl_id 分层
    import collections
    b = collections.defaultdict(list)
    for r in rows:
        if r["task"] == "add":
            b[r["tmpl_id"]].append(r)
    out = []
    per = max(1, n // max(1, len(b)))
    for k, v in sorted(b.items()):
        out.extend(v[-per:])
    return out[:n]


def gen(model, prompt, tokens, stoi, eos, max_new=MAX_NEW):
    cur = [stoi.get(c, stoi.get("<UNK>", 3)) for c in prompt] + [eos]
    o = []
    with torch.no_grad():
        for _ in range(max_new):
            lg = model(torch.tensor([cur], device="cuda"))
            nx = int(lg[0, -1].argmax())
            if nx == eos:
                break
            o.append(nx); cur.append(nx)
    return "".join(tokens[i] for i in o if 0 <= i < len(tokens) and i > 2).strip()


def evaluate(model, ev, tokens, stoi, eos):
    hit = sum(1 for r in ev if gen(model, r["prompt"], tokens, stoi, eos) == r["answer"])
    return hit / len(ev) if ev else 0.0


# ------------------------------------------------------------------ main
def main():
    global CKPT, OUT_SUFFIX, N_EVAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT, help="ckpt 路径或文件名（相对 runs/）")
    ap.add_argument("--n", type=int, default=N_EVAL)
    a = ap.parse_args()
    CKPT = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(RUNS, a.ckpt)
    N_EVAL = a.n
    OUT_SUFFIX = os.path.basename(CKPT).replace("_last.pt", "").replace("v2_", "")

    tok = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    stoi = {t: i for i, t in enumerate(tok)}
    eos = stoi["<EOS>"]
    ev = build_eval_set(tok, stoi)
    print("ckpt=%s  评测 n=%d（add 任务，按 tmpl_id 分层）" % (os.path.basename(CKPT), len(ev)))

    # 基线：全 fp16
    model, cfg, step = load_engine()
    base_acc = evaluate(model, ev, tok, stoi, eos)
    base_stats = apply_quant(model, {"attn": "fp16", "ffn": "fp16", "sea": "fp16", "other": "fp16"})
    base_bits = bit_report(base_stats)
    print("fp16 基线: exact=%.2f%%  总=%.2f MB  attn=%.1f%%"
          % (100 * base_acc, base_bits["total_MB"], base_bits["attn_pct"]))
    del model; torch.cuda.empty_cache()

    # 待测格子
    grids = [
        ("FFN=int4 (现状)",            {"ffn": "int4", "attn": "fp16"}),
        ("FFN=int4 + Attn=int4",       {"ffn": "int4", "attn": "int4"}),
        ("FFN=int4 + Attn=e3m0",       {"ffn": "int4", "attn": "e3m0"}),
        ("FFN=e3m0",                   {"ffn": "e3m0", "attn": "fp16"}),
        ("FFN=e3m0 + Attn=int4",       {"ffn": "e3m0", "attn": "int4"}),
        ("FFN=e3m0 + Attn=e3m0",       {"ffn": "e3m0", "attn": "e3m0"}),
        ("Attn=int4 only",             {"ffn": "fp16", "attn": "int4"}),
        ("Attn=e3m0 only",             {"ffn": "fp16", "attn": "e3m0"}),
        ("全 int4",                     {"ffn": "int4", "attn": "int4", "sea": "int4"}),
        ("全 e3m0",                     {"ffn": "e3m0", "attn": "e3m0", "sea": "e3m0"}),
    ]

    print()
    print("  %-24s %8s %8s %8s %9s  %s" %
          ("格子", "exact", "Δpp", "总MB", "attn占比", "判定"))
    rows = []
    for label, spec in grids:
        spec = dict(spec)
        spec.setdefault("sea", "fp16")
        spec.setdefault("other", "fp16")
        try:
            m, _, _ = load_engine()
            st = apply_quant(m, spec)
            br = bit_report(st)
            acc = evaluate(m, ev, tok, stoi, eos)
            d = 100 * (acc - base_acc)
            verdict = "可量化" if d > -2.0 else "掉点"
            if br["attn_pct"] <= 50.0 and d > -2.0:
                verdict += " / attn≤50%"
            print("  %-24s %7.2f%% %+7.1f %8.2f %8.1f%%  %s"
                  % (label, 100 * acc, d, br["total_MB"], br["attn_pct"], verdict))
            rows.append({"grid": label, "spec": spec, "exact": round(acc, 4),
                         "delta_pp": round(d, 2), "total_MB": br["total_MB"],
                         "attn_pct": br["attn_pct"], "verdict": verdict,
                         "detail": br["detail"]})
            del m; torch.cuda.empty_cache()
        except Exception as e:
            print("  %-24s  ERR %s" % (label, e))
            rows.append({"grid": label, "error": str(e)})

    out = {"experiment": "P0.71 分层量化（格式×部位）",
           "ckpt": os.path.basename(CKPT), "step": step,
           "n_eval": len(ev), "task": "add (分层 tmpl_id)",
           "baseline": {"exact": round(base_acc, 4), "bits": base_bits},
           "grids": rows,
           "criterion": {"acc_ok": "drop < 2pp", "attn_ok": "attn_pct <= 50%"}}
    op = os.path.join(RUNS, "v2_p0_71_layerwise_quant_%s.json" % OUT_SUFFIX)
    json.dump(out, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n-> %s" % op)


if __name__ == "__main__":
    main()
