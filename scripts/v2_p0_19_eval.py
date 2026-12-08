"""P0.19 评估：三栏三轴 + 2^5 全格 + 四类关断（全部来自真实 ckpt 前向）。

模式：
  full          主评估：锚点阶梯 33–3828（repeat/interr/noise）+ core + 三轴 + 四栏显存账
                + 与两条基线（P0.15 no-sea、P0.16A plain-sea）同题配对比较
  grid          2^5=32 格（rule/limit/readout/phase/recompute）填满
  counterfactual 四类关断 + 「压到看不见」验收

约定：
  - 分块前向 chunk=50（与训练一致），state 跨 chunk 传递；基线没有 persist_state，
    同一 chunk 切分但 state 不传 -> 「无持久状态」对照（不是全前缀，4GB 放不下 4k 全前缀）。
  - 切换开关只改评估期（sod_layer 的 _p019_* 默认关），不写回任何 ckpt。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL          # noqa: E402
from sod_v1_vocab import encode  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.path.join(RUNS, "v2_p0_19_coverage_last.pt")
PLAINSEA = os.path.join(RUNS, "v2_p0_16a_plainsea_ckpt_20000.pt")
NOSTATE = os.path.join(RUNS, "v2_p0_15_insert_sup_ckpt_100000.pt")
ANCHOR16 = os.path.join(RUNS, "v2_p0_16a_anchor_testset.json")
ANCHOR19 = os.path.join(RUNS, "v2_p0_19_anchor_long.json")
SEED = 20261209
CHUNK = 50

_s = importlib.util.spec_from_file_location("E15", os.path.join(ROOT, "scripts", "v2_p0_15_eval.py"))
E = importlib.util.module_from_spec(_s)
_s.loader.exec_module(E)


# ------------------------------------------------------------------ 基础
def load_vocab():
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    return toks, {t: i for i, t in enumerate(toks)}


TOKS, STOI = load_vocab()
EOS = STOI["<EOS>"]


class Eng:
    def __init__(self, model):
        self.model = model
        self.eos = EOS

    def encode(self, text):
        return [STOI.get(c, STOI["<UNK>"]) for c in text]

    def decode(self, ids):
        return "".join(TOKS[i] for i in ids if 0 <= i < len(TOKS) and i > 2)


def build(ckpt, overrides=None):
    blob = torch.load(ckpt, map_location=DEV, weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).to(DEV)
    miss, unexp = m.load_state_dict(blob["model"], strict=False)
    m.eval()
    return m, cfg, blob.get("step"), list(miss), list(unexp)


def apply_switches(m, sw):
    """只改评估期开关；返回恢复函数。"""
    saved = []
    for c in m.sea_cells:
        saved.append((c, c.wo_r.weight.detach().clone(),
                      getattr(c, "_p019_rule", "learned"),
                      getattr(c, "_p019_tie_lambda", False),
                      getattr(c, "_p019_grow", False), c.state_mode))
        c._p019_rule = "uniform" if not sw.get("rule", 1) else "learned"
        c._p019_tie_lambda = not bool(sw.get("phase", 1))
        c._p019_grow = not bool(sw.get("limit", 1))
        c._saved.pop("grow_slots", None)
        c.state_mode = "closed_form" if not sw.get("recompute", 1) else "converge"
        if not sw.get("readout", 1):
            with torch.no_grad():
                c.wo_r.weight.zero_()

    def restore():
        for (c, w, rule, tie, grow, sm) in saved:
            with torch.no_grad():
                c.wo_r.weight.copy_(w)
            c._p019_rule = rule
            c._p019_tie_lambda = tie
            c._p019_grow = grow
            c._saved.pop("grow_slots", None)
            c.state_mode = sm
    return restore


# ------------------------------------------------------------------ 分块生成
def prefill(m, ids, chunk=CHUNK, carry=True):
    """返回最后一个 chunk 的 last logits + state。carry=False 用于无状态基线。"""
    st = None
    last = None
    nch = 0
    with torch.no_grad():
        for s in range(0, ids.shape[1], chunk):
            lg, st = m(ids[:, s:s + chunk], None,
                       state_in=(st if carry else None), return_state=True)
            last = lg[:, -1]
            nch += 1
    return last, st, nch


def gen_full(m, prompt, max_new=6):
    """全前缀自回归（无持久状态模型的自然协议；短档对所有模型同口径）。"""
    cur = encode(prompt, STOI) + [EOS]
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            lg = m(torch.tensor([cur], device=DEV))
            nx = int(lg[0, -1].argmax())
            if nx == EOS:
                break
            out.append(nx)
            cur.append(nx)
    return "".join(TOKS[i] for i in out if 0 <= i < len(TOKS) and i > 2).strip()


def gen_state(m, prompt, max_new=6, chunk=CHUNK):
    """分块 prefill（state 跨 chunk 传递）；解码时冻结 prefill 末态。

    冻结的理由：chunk 内写入用 h=mean(H_chunk)（非因果），答案 token 若回写会污染文档记忆；
    冻结后 S 只承载 prompt，答案逐步读同一个 S。
    """
    cur = encode(prompt, STOI) + [EOS]
    last, st, _ = prefill(m, torch.tensor([cur], device=DEV), chunk, True)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            nx = int(last[0].argmax())
            if nx == EOS:
                break
            out.append(nx)
            lg, _ = m(torch.tensor([[nx]], device=DEV), None,
                      state_in=st, return_state=True)
            last = lg[:, -1]
    return "".join(TOKS[i] for i in out if 0 <= i < len(TOKS) and i > 2).strip()


def gen_window(m, prompt, max_new=6, win=CHUNK):
    """无状态基线的长档协议：分块前向（不传 state），解码只用最近 win 个 token。"""
    ids = encode(prompt, STOI) + [EOS]
    last, _, _ = prefill(m, torch.tensor([ids], device=DEV), CHUNK, False)
    ctx = ids[-win:]
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            nx = int(last[0].argmax())
            if nx == EOS:
                break
            out.append(nx)
            ctx = (ctx + [nx])[-win:]
            lg = m(torch.tensor([ctx], device=DEV))
            last = lg[:, -1]
    return "".join(TOKS[i] for i in out if 0 <= i < len(TOKS) and i > 2).strip()


def gen_chunked(m, prompt, max_new=6, chunk=CHUNK, carry=True, freeze_state=True):
    """兼容入口：carry=True -> 分块+state；否则按滑窗（无状态模型）。"""
    if carry:
        return gen_state(m, prompt, max_new, chunk)
    return gen_window(m, prompt, max_new, win=chunk)


# ------------------------------------------------------------------ 锚点评估
def load_anchors():
    a16 = json.load(open(ANCHOR16, encoding="utf-8"))
    a19 = json.load(open(ANCHOR19, encoding="utf-8"))
    rows16 = [{"id": s["id"], "tier": s["filler_count"], "kind": "repeat16",
               "prompt": s["prompt"], "gold": s["gold"],
               "recency_gold": s["recency_gold"], "tokens": s["n_chars"]}
              for s in a16["samples"]]
    rows19 = [{"id": s["id"], "tier": s["tier"], "kind": s["kind"],
               "prompt": s["prompt"], "gold": s["gold"],
               "recency_gold": s["recency_gold"], "tokens": s["n_chars"]}
              for s in a19["samples"]]
    return rows16, rows19


def eval_rows(m, rows, n=None, mode="state", chunk=CHUNK, collect_slots=False):
    rows = rows[:n] if n else rows
    hit = rec = 0
    preds = []
    slot_n = []
    vec, rec_vec = [], []
    for s in rows:
        if mode == "full":
            p = gen_full(m, s["prompt"])
        elif mode == "state":
            p = gen_state(m, s["prompt"], 6, chunk)
        else:
            p = gen_window(m, s["prompt"], 6, win=chunk)
        h = int(p == s["gold"])
        hit += h
        r = int(s["recency_gold"] is not None and p == s["recency_gold"])
        rec += r
        vec.append(h)
        rec_vec.append(r)
        if collect_slots:
            slot_n.append(int(getattr(m.sea_cells[0], "_saved", {}).get("grow_slots", 0)))
        if len(preds) < 6:
            preds.append({"gold": s["gold"], "pred": p, "recency": s["recency_gold"]})
    out = {"n": len(rows), "exact": hit, "rate": round(hit / len(rows), 4),
           "recency_hits": rec,
           "recency_rate": round(rec / len(rows), 4),
           "vectors": vec, "recency_vectors": rec_vec,
           "samples": preds}
    if collect_slots:
        out["grow_slots_max"] = max(slot_n) if slot_n else 0
    return out


# ------------------------------------------------------------------ 三轴 / 显存
def measure_axis(m, prompt_ids, gen_steps=4, chunk=CHUNK, repeats=3):
    best = None
    for _ in range(repeats):
        ids = torch.tensor([prompt_ids], device=DEV)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        last, st, nch = prefill(m, ids, chunk, carry=True)
        t1 = time.perf_counter()
        with torch.no_grad():
            for _ in range(gen_steps):
                nx = torch.tensor([[int(last[0].argmax())]], device=DEV)
                lg, st = m(nx, None, state_in=st, return_state=True)
                last = lg[:, -1]
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        cur = ((t1 - t0), (t2 - t1), ids.shape[1], nch)
        if best is None or cur[0] < best[0]:
            best = cur
    dt, dg, L, nch = best
    return {"tokens": int(L), "chunks": int(nch),
            "prefill_ms": round(dt * 1000, 2),
            "prefill_ms_per_token": round(dt * 1000 / L, 3),
            "gen_ms_per_token": round(dg * 1000 / gen_steps, 3),
            "timing": "min of %d runs" % repeats}


def peak_mem(m, prompt_ids, chunk=CHUNK, carry=True):
    ids = torch.tensor([prompt_ids], device=DEV)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        last, st, nch = prefill(m, ids, chunk, carry)
        _ = int(last[0].argmax())
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.memory_reserved()
    weights = sum(p.numel() * p.element_size() for p in m.parameters())
    state_b = 0
    if st is not None and torch.is_tensor(st[0]):
        state_b = sum(int(x.numel() * x.element_size()) for x in st)
    use_grow = (bool(getattr(m.sea_cells[0], "_p019_grow", False))
                if m.sea_cells else False)
    grow_slots = (int(getattr(m.sea_cells[0], "_saved", {}).get("grow_slots", 0))
                  if use_grow else 0)
    out = {
        "tokens": int(ids.shape[1]), "chunks": nch,
        "base_alloc_GB": round(base / 1e9, 4),
        "peak_alloc_GB": round(peak / 1e9, 4),
        "peak_delta_MB": round((peak - base) / 1e6, 2),
        "reserved_GB": round(reserved / 1e9, 4),
        "account_4": {
            "weights_MB": round(weights / 1e6, 2),
            "state_MB": round(state_b / 1e6, 4),
            "kv_cache_MB": 0.0,
            "kv_cache_note": "无 KV cache：chunk 各自重算，状态走 S 而非 attention cache",
            "cuda_context_reserved_MB": round((reserved - peak) / 1e6, 2),
            "activations_MB_approx": round((peak - base - state_b) / 1e6, 2),
            "activations_note": "≈峰值增量−state；含输入 embedding/logits/临时张量，近似值",
        },
        "grow_slots": grow_slots,
    }
    del ids
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ core 探针
def core_battery(n_state=10, n_l7=10):
    rng = random.Random(SEED)
    all_pairs = [(a, b) for a in range(1, 51) for b in range(1, 51)]
    ps = rng.sample(all_pairs, max(n_state, n_l7))
    bat = {"state_V0": [], "list_ins_p2_T6": []}
    for (a, b) in ps[:n_state]:
        dA, dB = E.deltas(a, b)
        gold = "%d,%d" % (a - dA, b + dB)
        bat["state_V0"].append((E.STATE_T["V0"] % {"a0": a, "b0": b,
                                                   "dA": dA, "dB": dB}, gold))
    for (a, b) in ps[:n_l7]:
        x, y, z, w = E.legal(a, b)
        gold, _ = E.list_answer("ins", 2, x, y, z, w)
        bat["list_ins_p2_T6"].append((E.list_prompt("ins", 2, E.HELDOUT_TAILS["T6"],
                                                    x, y, z, w), gold))
    return bat


def eval_core(m, bat):
    eng = Eng(m)
    out = {}
    for k, items in bat.items():
        hits = [1 if E.gen(eng, p) == g else 0 for (p, g) in items]
        out[k] = {"n": len(hits), "rate": round(sum(hits) / len(hits), 4),
                  "vectors": hits}
    return out


def boot_ci(a, b, n=1000, seed=SEED):
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    rng = random.Random(seed)
    d = sorted(sum(b[i] - a[i] for i in rng.choices(range(m), k=m)) / m
               for _ in range(n))
    return [round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)]


# ------------------------------------------------------------------ 主评估
def run_full(ckpt):
    m, cfg, step, miss, unexp = build(ckpt)
    rows16, rows19 = load_anchors()
    ladder = {}
    # 短档（33–499）：全前缀自回归，P0.19 与基线同口径（注意力可直达，不依赖 state）
    for tier in sorted({r["tier"] for r in rows16}):
        sub = [r for r in rows16 if r["tier"] == tier]
        ladder["%d_repeat16" % tier] = eval_rows(m, sub, n=50, mode="full")
    # 568 token 正控制：全前缀（570 token 放得下）——若此档能答而 state 档不能，说明 state 没承载
    t34 = [r for r in rows19 if r["tier"] == 34 and r["kind"] == "repeat"]
    ladder["568_full_control"] = eval_rows(m, t34, n=10, mode="full")
    # 长档（568–3828）：分块 + 冻结 state（主判据）
    for kind in ("repeat", "interr", "noise"):
        for tier in sorted({r["tier"] for r in rows19}):
            sub = [r for r in rows19 if r["tier"] == tier and r["kind"] == kind]
            ladder["%d_%s" % (tier, kind)] = eval_rows(m, sub, n=15, mode="state")
    core = eval_core(m, core_battery())
    # 三轴：同一批真实 prompt，长度阶梯
    tier_ids = {}
    for tier in (34, 137, 240):
        s = next(r for r in rows19 if r["tier"] == tier and r["kind"] == "repeat")
        tier_ids[tier] = encode(s["prompt"], STOI) + [EOS]
    axes = {str(k): measure_axis(m, v) for k, v in tier_ids.items()}
    mem = {}
    for tier in (34, 137, 210, 240):
        s = next(r for r in rows19 if r["tier"] == tier and r["kind"] == "repeat")
        mem[str(tier)] = peak_mem(m, encode(s["prompt"], STOI) + [EOS])
    a = torch.stack([c.a_of() for c in m.sea_cells]).detach().cpu()
    return {
        "ckpt": os.path.basename(ckpt), "step": step,
        "init_missing": len(miss), "init_unexpected": len(unexp),
        "cfg": {"affine_state": bool(cfg.affine_state), "persist_state": bool(cfg.persist_state),
                "state_mode": cfg.state_mode, "chunk": CHUNK},
        "a_after_train": [[round(float(v), 6) for v in row] for row in a],
        "ladder": ladder, "core": core, "axes": axes, "mem": mem,
    }


def run_baseline(ckpt, label, rows16, rows19):
    m, cfg, step, miss, unexp = build(ckpt)
    per = {}
    for tier in sorted({r["tier"] for r in rows16}):
        sub = [r for r in rows16 if r["tier"] == tier]
        per["%d_repeat16" % tier] = eval_rows(m, sub, n=50, mode="full")
    for kind in ("repeat", "interr", "noise"):
        for tier in (34, 240):
            sub = [r for r in rows19 if r["tier"] == tier and r["kind"] == kind]
            per["%d_%s" % (tier, kind)] = eval_rows(m, sub, n=10, mode="window")
    s = next(r for r in rows19 if r["tier"] == 240 and r["kind"] == "repeat")
    ids = encode(s["prompt"], STOI) + [EOS]
    return {"label": label, "ckpt": os.path.basename(ckpt), "step": step,
            "protocol": {"short": "full-prefix", "long": "sliding-window(50)，无持久状态"},
            "anchors": per,
            "axes": measure_axis(m, ids),
            "mem": peak_mem(m, ids, carry=False)}


# ------------------------------------------------------------------ 32 格
def battery(rows19, n=12):
    rng = random.Random(SEED)
    b = {}
    for key, filt in (("t34_repeat", lambda r: r["tier"] == 34 and r["kind"] == "repeat"),
                      ("t240_repeat", lambda r: r["tier"] == 240 and r["kind"] == "repeat"),
                      ("t240_interr", lambda r: r["tier"] == 240 and r["kind"] == "interr"),
                      ("t240_noise", lambda r: r["tier"] == 240 and r["kind"] == "noise")):
        sub = [r for r in rows19 if filt(r)]
        b[key] = rng.sample(sub, n)
    return b


def run_grid(ckpt, out_path, quick=False):
    m, cfg, step, miss, unexp = build(ckpt)
    _, rows19 = load_anchors()
    bat = battery(rows19, 4 if quick else 12)
    slots = next(r for r in rows19 if r["tier"] == 240 and r["kind"] == "repeat")
    ids240 = encode(slots["prompt"], STOI) + [EOS]
    core_bat = {"state_V0": core_battery()["state_V0"][:2 if quick else 10],
                "list_ins_p2_T6": core_battery()["list_ins_p2_T6"][:2 if quick else 10]}
    cells = []
    import itertools
    factors = ["rule", "limit", "readout", "phase", "recompute"]
    all_bits = list(itertools.product([0, 1], repeat=5))
    if quick:
        keep = [sw for sw in all_bits
                if sum(sw) == 5 or sum(sw) == 4]
        all_bits = keep
    for bits in all_bits:
        sw = dict(zip(factors, bits))
        restore = apply_switches(m, sw)
        try:
            res = {}
            for k, rows in bat.items():
                res[k] = eval_rows(m, rows, mode="state", collect_slots=True)
            core = eval_core(m, core_bat)
            ax = measure_axis(m, ids240)
            mem = peak_mem(m, ids240)
            exact = (sum(res[k]["exact"] for k in ("t34_repeat", "t240_repeat", "t240_interr"))
                     / sum(res[k]["n"] for k in ("t34_repeat", "t240_repeat", "t240_interr")))
            addr = round(res["t240_repeat"]["rate"] - res["t240_repeat"]["recency_rate"], 4)
            cells.append({
                "factors": sw, "status": "MEASURED",
                "exact": {k: {"rate": v["rate"], "n": v["n"]} for k, v in res.items()},
                "exact_mean": round(exact, 4),
                "anchor_minus_recency": addr,
                "core": {"state_V0": core["state_V0"]["rate"],
                         "list_ins_p2_T6": core["list_ins_p2_T6"]["rate"]},
                "axes": {"ms_per_token": ax["prefill_ms_per_token"],
                         "gen_ms_per_token": ax["gen_ms_per_token"],
                         "peak_mem_GB": mem["peak_alloc_GB"]},
                "memory": {"state_MB": mem["account_4"]["state_MB"],
                           "grow_slots": mem["grow_slots"]},
                "three_columns": {
                    "memory": {"peak_delta_MB": mem["peak_delta_MB"],
                               "state_MB": mem["account_4"]["state_MB"]},
                    "long_context": {"t240_repeat": res["t240_repeat"]["rate"],
                                     "t240_interr": res["t240_interr"]["rate"],
                                     "t240_noise": res["t240_noise"]["rate"]},
                    "addressability": {"anchor_minus_recency": addr,
                                       "t34_minus_t240": round(
                                           res["t34_repeat"]["rate"] - res["t240_repeat"]["rate"], 4)},
                },
            })
        finally:
            restore()
    obj = {"experiment": "P0.19 2^5=32 格（rule/limit/readout/phase/recompute）",
           "ckpt": os.path.basename(ckpt), "step": step, "chunk": CHUNK,
           "factor_definition": {
               "rule": "1=训练所得覆盖律；0=冻结回均匀衰减 a=0.5 + 全写平均",
               "limit": "1=固定 4 槽；0=每 chunk 追加槽（S 随 L 增长，仅对照）",
               "readout": "1=wo_r 读出开；0=wo_r 置零（S 不参与输出）",
               "phase": "1=逐槽 λ（4 条慢模态）；0=共享一个 λ（相位合并）",
               "recompute": "1=converge 迭代；0=closed_form 一次求值",
           },
           "battery": {k: [r["id"] for r in v] for k, v in bat.items()},
           "cells": cells}
    json.dump(obj, open(os.path.join(RUNS, out_path), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("grid ->", out_path, "cells", len(cells))
    return obj


# ------------------------------------------------------------------ 四类关断
def run_counterfactual(ckpt, detach_ckpt=None, quick=False):
    m, cfg, step, miss, unexp = build(ckpt)
    _, rows19 = load_anchors()
    rng = random.Random(SEED)
    n = 5 if quick else 20
    long_rep = rng.sample([r for r in rows19 if r["tier"] == 240 and r["kind"] == "repeat"], n)
    long_int = rng.sample([r for r in rows19 if r["tier"] == 240 and r["kind"] == "interr"], n)
    t34 = rng.sample([r for r in rows19 if r["tier"] == 34 and r["kind"] == "repeat"], n)
    noise = rng.sample([r for r in rows19 if r["tier"] == 240 and r["kind"] == "noise"], n)
    ids240 = encode(long_rep[0]["prompt"], STOI) + [EOS]
    ids34 = encode(t34[0]["prompt"], STOI) + [EOS]

    def snap(label, sw):
        restore = apply_switches(m, sw)
        try:
            r = {"label": label, "switches": sw,
                 "t34_repeat": eval_rows(m, t34, mode="state"),
                 "t240_repeat": eval_rows(m, long_rep, mode="state"),
                 "t240_interr": eval_rows(m, long_int, mode="state"),
                 "t240_noise": eval_rows(m, noise, mode="state"),
                 "axes_240": measure_axis(m, ids240),
                 "axes_34": measure_axis(m, ids34),
                 "mem_240": peak_mem(m, ids240)}
            return r
        finally:
            restore()

    base = snap("all_on（训练配置）", {"rule": 1, "limit": 1, "readout": 1,
                                       "phase": 1, "recompute": 1})
    arms = {}
    arms["1_frozen_uniform"] = snap("覆盖律冻结回均匀衰减+全写平均",
                                    {"rule": 0, "limit": 1, "readout": 1,
                                     "phase": 1, "recompute": 1})
    arms["2_state_grows"] = snap("S 随 L 增长（槽追加，仅对照）",
                                 {"rule": 1, "limit": 0, "readout": 1,
                                  "phase": 1, "recompute": 1})
    arms["3_readout_off"] = snap("读出关断（wo_r=0，S 不进输出）",
                                 {"rule": 1, "limit": 1, "readout": 0,
                                  "phase": 1, "recompute": 1})
    arms["4_recompute_off"] = snap("持续重算 off（closed_form 一次求值）",
                                   {"rule": 1, "limit": 1, "readout": 1,
                                    "phase": 1, "recompute": 0})
    arms["5_phase_off"] = snap("λ 相位合并（逐槽->共享）",
                               {"rule": 1, "limit": 1, "readout": 1,
                                "phase": 0, "recompute": 1})
    detach = None
    if detach_ckpt and os.path.exists(detach_ckpt):
        md, cd, sd, _, _ = build(detach_ckpt)
        detach = {"ckpt": os.path.basename(detach_ckpt), "step": sd,
                  "t34_repeat": eval_rows(md, t34, mode="state"),
                  "t240_repeat": eval_rows(md, long_rep, mode="state"),
                  "t240_interr": eval_rows(md, long_int, mode="state"),
                  "t240_noise": eval_rows(md, noise, mode="state"),
                  "core": eval_core(md, core_battery())}
    # 记忆增长对照：同一模型 limit=0 在 3828 token 的峰值 vs limit=1
    mem_grow = None
    restore = apply_switches(m, {"rule": 1, "limit": 0, "readout": 1,
                                 "phase": 1, "recompute": 1})
    try:
        s = next(r for r in rows19 if r["tier"] == 240 and r["kind"] == "repeat")
        mem_grow = peak_mem(m, encode(s["prompt"], STOI) + [EOS])
    finally:
        restore()

    def delta(a, b, key="rate"):
        return round(b[key] - a[key], 4)

    obj = {
        "experiment": "P0.19 四类关断 + 压到看不见验收",
        "ckpt": os.path.basename(ckpt), "step": step,
        "base": base, "arms": arms, "detach_arm": detach,
        "effects": {
            "1_frozen_uniform": {
                "t240_repeat_delta": delta(base["t240_repeat"], arms["1_frozen_uniform"]["t240_repeat"]),
                "t240_interr_delta": delta(base["t240_interr"], arms["1_frozen_uniform"]["t240_interr"]),
                "t240_noise_delta": delta(base["t240_noise"], arms["1_frozen_uniform"]["t240_noise"]),
                "t34_delta": delta(base["t34_repeat"], arms["1_frozen_uniform"]["t34_repeat"]),
            },
            "3_readout_off": {
                "t240_repeat_delta": delta(base["t240_repeat"], arms["3_readout_off"]["t240_repeat"]),
                "t240_interr_delta": delta(base["t240_interr"], arms["3_readout_off"]["t240_interr"]),
                "t34_delta": delta(base["t34_repeat"], arms["3_readout_off"]["t34_repeat"]),
            },
            "4_recompute_off": {
                "t240_repeat_delta": delta(base["t240_repeat"], arms["4_recompute_off"]["t240_repeat"]),
                "ms_ratio": round(arms["4_recompute_off"]["axes_240"]["prefill_ms"]
                                  / base["axes_240"]["prefill_ms"], 4),
            },
            "5_phase_off": {
                "t240_repeat_delta": delta(base["t240_repeat"], arms["5_phase_off"]["t240_repeat"]),
            },
            "2_state_grows_memory": {
                "normal_3828": base["mem_240"],
                "grow_3828": mem_grow,
                "delta_peak_delta_MB": round(mem_grow["peak_delta_MB"]
                                             - base["mem_240"]["peak_delta_MB"], 3),
                "state_slots_grow": mem_grow["grow_slots"],
            },
        },
        "memory_ladder": None,
    }
    json.dump(obj, open(os.path.join(RUNS, "v2_p0_19_counterfactual.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print("counterfactual -> v2_p0_19_counterfactual.json")
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["full", "grid", "counterfactual", "selftest"])
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default="v2_p0_19_train_20k.json")
    ap.add_argument("--detach-ckpt", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.mode == "full":
        obj = run_full(args.ckpt)
        _, rows19 = load_anchors()
        rows16, _ = load_anchors()
        base = run_baseline(NOSTATE, "P0.15 no-sea（无持久状态）", rows16, rows19)
        plain = run_baseline(PLAINSEA, "P0.16A plain-sea（20k，无跨 chunk 状态）", rows16, rows19)
        obj["baselines"] = {"no_state": base, "plain_sea": plain}
        obj["protocol"] = {
            "short_16A_33_499": "全前缀自回归（三个模型同口径）",
            "long_512_4096": "P0.19=分块50+冻结 state 解码；基线=滑窗50 解码（无持久状态）",
            "state_write": "h=mean(H_chunk)（chunk 内非因果，故解码冻结 state）",
        }
        comp = {}
        for key in ("0_repeat16", "4_repeat16", "28_repeat16",
                    "34_repeat", "240_repeat", "240_interr", "240_noise"):
            a = obj["ladder"][key]["vectors"]
            m_n = min(len(a), len(base["anchors"][key]["vectors"]),
                      len(plain["anchors"][key]["vectors"]))
            a = a[:m_n]
            bn = base["anchors"][key]["vectors"][:m_n]
            bp = plain["anchors"][key]["vectors"][:m_n]
            comp[key] = {
                "n": m_n,
                "p019": round(sum(a) / m_n, 4),
                "no_state": round(sum(bn) / m_n, 4),
                "plain_sea": round(sum(bp) / m_n, 4),
                "diff_vs_no_state": round(sum(x - b for b, x in zip(bn, a)) / m_n, 4),
                "ci95_vs_no_state": boot_ci(a, bn),
                "diff_vs_plain_sea": round(sum(x - b for b, x in zip(bp, a)) / m_n, 4),
                "ci95_vs_plain_sea": boot_ci(a, bp),
            }
        obj["paired_bootstrap"] = comp
        json.dump(obj, open(os.path.join(RUNS, args.out), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print("full ->", args.out)
        print(" key:", {k: v["rate"] for k, v in obj["ladder"].items()})
    elif args.mode == "grid":
        run_grid(args.ckpt, args.out, quick=args.quick)
    elif args.mode == "counterfactual":
        run_counterfactual(args.ckpt, args.detach_ckpt, quick=args.quick)
    else:
        m, cfg, step, _, _ = build(args.ckpt)
        if not getattr(cfg, "affine_state", False):
            print("[selftest] ckpt 无仿射参数 -> 用随机初始化的仿射模型仅验接线")
            m, cfg, step, _, _ = build(args.ckpt, {
                "no_sea": False, "affine_state": True, "persist_state": True,
                "state_mode": "closed_form", "grad_checkpoint": False})
        rows16, rows19 = load_anchors()
        r = next(r for r in rows19 if r["tier"] == 34 and r["kind"] == "interr")
        print(json.dumps({
            "step": step, "a": [[round(float(v), 4) for v in row] for row in
                                torch.stack([c.a_of() for c in m.sea_cells]).detach().cpu()],
            "gen": gen_chunked(m, r["prompt"], 4, CHUNK, True),
            "gold": r["gold"], "tokens": r["tokens"],
            "ms": measure_axis(m, encode(r["prompt"], STOI) + [EOS]),
        }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
