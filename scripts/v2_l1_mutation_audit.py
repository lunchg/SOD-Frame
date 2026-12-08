"""V2.0 · L1 魔改的纯推理审计（不训练、不改结构、不碰 test、不混入 0.5OC 判据）。

四项：
  1) 位置编码外推：序列 384/512/1024/2048/4096，报 PPL + 生成质量，找失效长度
  2) 滑动窗口 Attention：推理时全局换窗口 512/1024/2048，报短序列（384）准确率变化
  3) FFN 降维：推理时 FFN 4x -> 2x，报准确率变化（只作诊断）
  4) config 确认：报 max_position_embeddings / rope_theta / sliding_window 当前值

前置事实（已读代码确认，本脚本会复核并写进产物）：
  sod_layer.py 的 SODModel.forward 只有 `x = self.emb(ids)`，**没有加任何位置编码**；
  SelfAttention 只做 causal mask，没有相对位置、没有 RoPE、没有位置 bias。
  也就是说当前基底是「无位置编码的因果 Transformer」。

写 runs/v2_l1_mutation_audit.json。
usage: python v2_l1_mutation_audit.py [ckpt]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import v2_capability_diag3 as D          # noqa: E402
from sod_layer import SelfAttention     # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt")
OUT = os.path.join(RUNS, "v2_l1_mutation_audit.json")

LENGTHS = [384, 512, 1024, 2048, 4096]
SHORT_LEN = 384
N_PPL = 24          # PPL 用多少条 dev 拼接
N_ACC = 60          # 准确率用多少条 dev
WINDOWS = [512, 1024, 2048]
FFN_MULTS = [2]


# ---------------------------------------------------------------- 工具
def load_vocab():
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"),
                          encoding="utf-8"))["tokens"]
    return toks, {t: i for i, t in enumerate(toks)}


def build_pool(stoi, n_seqs=200):
    """把 dev 全量编码成 (prompt_ids, answer_ids) 池，用于拼真实长上下文。"""
    rows = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:n_seqs]
    pool = []
    for r in rows:
        p = [stoi.get(c, stoi["<UNK>"]) for c in r["prompt"]] + [2]
        a = [stoi.get(c, stoi["<UNK>"]) for c in r["answer"]] + [2]
        pool.append((p, a, r["answer"]))
    return pool


def longctx_eval(eng, pool, target_len, target_idx=None):
    """固定同一条目标样本，只变前缀长度 -> 排除「换样本」的混淆。

    返回 (ppl_on_target_answer, ce, prefix_len, gen_text, gold)。
    """
    tgt = pool[(target_idx if target_idx is not None else len(pool) - 1) % len(pool)]
    tp, ta, gold = tgt
    ctx = []
    k = 0
    while len(ctx) < target_len and k < len(pool):
        p, a, _ = pool[k]
        if (p, a, _) is tgt:
            k += 1
            continue
        ctx += p + a
        k += 1
    if not ctx:                       # 池子太小则退化
        ctx = list(tp)
    ids = ctx + tp + ta
    n_pred = len(ta)
    x = torch.tensor([ids[:-1]], device="cuda")
    y = torch.tensor([ids[1:]], device="cuda")
    with torch.no_grad():
        logits = eng.model(x)
    ce = float(torch.nn.functional.cross_entropy(logits[0, -n_pred:, :],
                                                 y[0, -n_pred:]))
    cur = list(ctx + tp)
    out = []
    with torch.no_grad():
        for _ in range(8):
            lg = eng.model(torch.tensor([cur], device="cuda"))
            nxt = int(lg[0, -1].argmax())
            if nxt == eng.eos:
                break
            out.append(nxt)
            cur.append(nxt)
    return float(np.exp(ce)), ce, len(ctx), eng.decode(out), gold


def exp1_position(eng, pool):
    rows = []
    # 固定目标样本（取最后一条），遍历前缀长度
    for L in LENGTHS:
        try:
            ppl, ce, prefix_len, gtext, gold = longctx_eval(eng, pool, L)
            uniq = len(set(gtext))
            rows.append({"length": L, "prefix_tokens": prefix_len,
                         "ppl_on_answer": round(ppl, 3), "ce_on_answer": round(ce, 4),
                         "gen_text": gtext, "gold": gold,
                         "gen_unique": uniq, "degenerate": bool(uniq <= 2),
                         "exact_match": bool(gtext and gold and gold.startswith(gtext[0]))})
            print("  L=%-5d prefix=%-5d ppl(ans)=%9.3f ce=%.4f gen=%-12s gold=%-8s em=%s%s"
                  % (L, prefix_len, ppl, ce, json.dumps(gtext, ensure_ascii=False),
                     json.dumps(gold, ensure_ascii=False),
                     rows[-1]["exact_match"], " DEGEN" if rows[-1]["degenerate"] else ""),
                  flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"length": L, "error": "cuda OOM"})
            print("  L=%-5d OOM" % L, flush=True)
    ok = [r for r in rows if "ppl_on_answer" in r]
    fail = None
    if ok:
        base = ok[0]["ppl_on_answer"]
        for r in ok[1:]:
            if r["ppl_on_answer"] > base * 1.5:
                fail = r["length"]
                break
    return rows, fail


def acc_after_edit(eng, dev, n=N_ACC):
    """短序列（384 以内）任务准确率：贪心生成与 answer 首字符匹配。"""
    hit = 0
    with torch.no_grad():
        for r in dev[:n]:
            p = eng.encode(r["prompt"]) + [2]
            cur = list(p)
            gen = []
            for _ in range(8):
                logits = eng.model(torch.tensor([cur], device="cuda"))
                nxt = int(logits[0, -1].argmax())
                if nxt == eng.eos:
                    break
                gen.append(nxt)
                cur.append(nxt)
            pred = eng.decode(gen)
            if pred and r["answer"].startswith(pred[0]):
                hit += 1
    return hit / n


# ---------------------------------------------------------------- 实验
def exp2_sliding_window(eng, pool, dev_rows):
    """推理时把全局 causal 换成窗口 causal。

    关键：窗口 W 只有在序列长度 T > W 时才生效。短序列（384）上所有窗口都等价于全局，
    因此同时报两档：T=384（短，应与全局完全一致）与 T=2048（长，窗口才真正截断）。
    """
    orig = SelfAttention.forward

    def make_patched(window):
        def patched(self, x, causal=True):
            B, T, Dd = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(B, T, self.h, self.dh).transpose(1, 2)
            k = k.view(B, T, self.h, self.dh).transpose(1, 2)
            v = v.view(B, T, self.h, self.dh).transpose(1, 2)
            att = (q @ k.transpose(-1, -2)) / np.sqrt(self.dh)
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
            if window < T:
                far = torch.tril(torch.ones(T, T, device=x.device,
                                            dtype=torch.bool), -window)
                mask = mask | far
            att = att.masked_fill(mask, float("-inf"))
            att = att.softmax(-1)
            y = (att @ v).transpose(1, 2).reshape(B, T, Dd)
            return self.o(y)
        return patched

    res = {"short_seq_384": {}, "long_seq_2048": {}}
    base_acc = acc_after_edit(eng, dev_rows)
    res["short_seq_384"]["global"] = round(base_acc, 4)
    base_ce_long = longctx_eval(eng, pool, 2048)[1]
    res["long_seq_2048"]["global"] = round(base_ce_long, 4)
    print("  short(384) global acc=%.4f | long(2048) global ce=%.4f"
          % (base_acc, base_ce_long), flush=True)

    for w in WINDOWS:
        SelfAttention.forward = make_patched(w)
        try:
            a = acc_after_edit(eng, dev_rows)
            c = longctx_eval(eng, pool, 2048)[1]
            res["short_seq_384"]["window_%d" % w] = round(a, 4)
            res["long_seq_2048"]["window_%d" % w] = round(c, 4)
            print("  window=%-5d short acc=%.4f (%+.4f) | long ce=%.4f (%+.4f)"
                  % (w, a, a - base_acc, c, c - base_ce_long), flush=True)
        finally:
            SelfAttention.forward = orig
    return res, base_acc, base_ce_long


def exp3_ffn(eng, dev):
    """推理时 FFN 4x -> 2x：把 fc1 的后半输出/ fc2 的后半输入砍掉（等价于 2x 子网络）。"""
    from sod_layer import FFN
    orig = FFN.forward

    def patched(self, x):
        h = torch.nn.functional.gelu(self.fc1(x))
        half = h.shape[-1] // 2
        return self.fc2(torch.cat([h[..., :half],
                                   torch.zeros_like(h[..., half:])], dim=-1))

    base_acc = acc_after_edit(eng, dev)
    FFN.forward = patched
    try:
        a = acc_after_edit(eng, dev)
    finally:
        FFN.forward = orig
    print("  ffn 4x acc=%.4f | ffn 2x acc=%.4f (delta %+.4f)"
          % (base_acc, a, a - base_acc), flush=True)
    return {"ffn_4x": round(base_acc, 4), "ffn_2x": round(a, 4),
            "delta": round(a - base_acc, 4)}


def exp4_config(eng):
    cfg = eng.cfg
    fields = {}
    for k in ("d_model", "n_layers", "n_heads", "d_state", "slots", "K",
              "sea_every_n", "vocab_size", "ffn_mult", "attn_temp"):
        fields[k] = getattr(cfg, k, None)
    # 位置编码相关：模型里没有这些字段，也没有对应模块
    has_pos_param = any("pos" in n.lower() or "rope" in n.lower()
                        for n, _ in eng.model.named_parameters())
    return {
        "fields": fields,
        "max_position_embeddings": None,
        "rope_theta": None,
        "sliding_window": None,
        "position_encoding": "none",
        "evidence": ("SODModel.forward: x = self.emb(ids)，之后直接进 layers；"
                     "SelfAttention 只有 causal mask（torch.triu），无相对位置/无 RoPE/无位置 bias"),
        "has_position_parameter": bool(has_pos_param),
        "note": "无位置编码 -> 上下文长度在结构上没有硬上限，只有注意力 O(T^2) 与显存上限；"
                "但模型没被训练过长序列，外推靠的是字符级齐次性而不是位置泛化",
    }


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing checkpoint: %s" % CKPT)
    eng = D.Engine(CKPT)
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))
    toks, stoi = load_vocab()
    pool = build_pool(stoi, 400)

    print("== 4) config")
    cfg4 = exp4_config(eng)
    print("   position_encoding=%s has_pos_param=%s"
          % (cfg4["position_encoding"], cfg4["has_position_parameter"]))

    print("== 1) position extrapolation (真实长上下文：不同样本拼接，只量末尾答案)")
    rows1, fail_len = exp1_position(eng, pool)

    print("== 2) sliding window")
    win, base_acc, base_ce_long = exp2_sliding_window(eng, pool, dev)

    print("== 3) FFN 4x -> 2x")
    ffn = exp3_ffn(eng, dev)

    short_cost = {k: round(v - base_acc, 4)
                  for k, v in win["short_seq_384"].items() if k != "global"}
    long_cost = {k: round(v - base_ce_long, 4)
                 for k, v in win["long_seq_2048"].items() if k != "global"}
    one_line = (
        "当前基底无位置编码（max_position_embeddings/rope_theta/sliding_window 均不存在），"
        "上下文硬上限只受 O(T^2) 显存约束；固定目标样本、变前缀长度时末尾答案 PPL "
        "在 %s 之前保持可用%s；滑动窗口：短序列(384)代价 %s、长序列(2048,窗口才生效)CE 代价 %s；"
        "FFN 4x->2x 代价 %+.4f"
        % (fail_len or ">=4096",
           "" if fail_len else "（4096 仍未失效）",
           json.dumps(short_cost, ensure_ascii=False),
           json.dumps(long_cost, ensure_ascii=False), ffn["delta"]))

    out = {
        "experiment": "V2.0 · L1 魔改纯推理审计（不训练；不混入 0.5OC 判据）",
        "ckpt": os.path.basename(CKPT), "step": eng.step,
        "note": "L1=组件替换，本审计只做诊断；L2 数据流重组待 0.5OC 后；L3 不做了",
        "check4_config": cfg4,
        "check1_position_extrapolation": {
            "lengths": LENGTHS, "rows": rows1,
            "first_failure_length": fail_len,
            "failure_rule": "末尾答案 PPL > 1.5x 的 384 基线",
            "gen_quality": {str(r["length"]): {"text": r.get("gen_text"),
                                               "gold": r.get("gold"),
                                               "unique": r.get("gen_unique"),
                                               "exact_match": r.get("exact_match"),
                                               "degenerate": r.get("degenerate")}
                            for r in rows1 if "ppl_on_answer" in r},
        },
        "check2_sliding_window": {
            "protocol": "推理时把全局 causal 换成窗口 causal（窗口外的 key 被 mask）",
            "short_seq_len": SHORT_LEN,
            "results": win,
            "cost_short_acc": short_cost,
            "cost_long_ce": long_cost,
            "caveat": "窗口只有在 长序列 2048 > 窗口 时才真正截断；短序列 384 全部等价于全局"
                      "（所以短序列代价应恰好为 0，可作为实现自检）。"
                      "长序列的 CE 代价是零样本外推下的上界，重训后才可评估真实代价",
        },
        "check3_ffn_dim": {
            "method": "推理时把 fc1 后半的激活置零（等价 4x->2x 子网络），不重训",
            "result": ffn,
            "caveat": "只作诊断；真实降维需要重训，此数字偏保守（未训练适配）",
        },
        "one_line": one_line,
        "for_v2_long_context_design": {
            "hard_limit": "无位置编码 -> 结构无硬上限，只有显存 O(T^2)",
            "implication": "要真正支持长上下文，应加位置编码（RoPE 最省事）而不是靠无位置的齐次性",
            "sliding_window": "L1 可直接替换，但需重训才能评估收益",
            "ffn_2x": "可省一半 FFN 参数/算力，代价见 check3",
        },
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nONE_LINE:", one_line)
    print("written", OUT)


if __name__ == "__main__":
    main()
