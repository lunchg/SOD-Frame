"""P0.19-0 预检：配置哈希 / 默认 state_mode / a 初值 / 参数清单 / 老 ckpt 回归 / 资产清单。

只读真实 ckpt，不训练、不写 ckpt。产物 runs/v2_p0_19_preflight.json。

四项：
 (1) 配置哈希、state_mode 默认 fixed_k、老 ckpt 回归 3+4→7
 (2) a=exp(-softplus(λ)) 初值 0.5 的分布；W_w/α/log_lambda/route_w/wo_r 同 state_dict + requires_grad
 (3) 复用资产（P0.15 ckpt / 锚点集 / 训练集 / 32 格模具）清单与哈希
 (4) 额外：单 chunk（S_prev=0）下 ∂S*/∂λ ≡ 0 的数值恒等检查（决定跨 chunk 训练的必要性）
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import sod_layer as SL          # noqa: E402
from sod_v1_vocab import encode  # noqa: E402

CKPT = os.path.join(RUNS, "v2_p0_15_insert_sup_ckpt_100000.pt")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

P19_OVERRIDES = {
    "no_sea": False,
    "affine_state": True,
    "persist_state": True,
    "state_mode": "converge",
    "state_tol": 1e-6,
    "max_state_iters": 32,
    "state_damping": 0.0,
    "recompute_on": True,
    "grad_checkpoint": False,
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cfg_hash(d):
    canon = json.dumps({k: d[k] for k in sorted(d) if not k.startswith("_")},
                       ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest(), canon


def load_vocab():
    toks = json.load(open(os.path.join(RUNS, "sod_v1_vocab.json"), encoding="utf-8"))["tokens"]
    return toks, {t: i for i, t in enumerate(toks)}


def build(overrides):
    blob = torch.load(CKPT, map_location=DEV, weights_only=False)
    cfg = SimpleNamespace(**blob["cfg"])
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    m = SL.SODModel(cfg).to(DEV)
    miss, unexp = m.load_state_dict(blob["model"], strict=False)
    return m, cfg, blob, list(miss), list(unexp)


def gen(m, stoi, toks, prompt, max_new=8):
    eos = stoi["<EOS>"]
    with torch.no_grad():
        cur = [stoi.get(c, stoi["<UNK>"]) for c in prompt] + [eos]
        out = []
        for _ in range(max_new):
            lg = m(torch.tensor([cur], device=DEV))
            nx = int(lg[0, -1].argmax())
            if nx == eos:
                break
            out.append(nx)
            cur.append(nx)
    return "".join(toks[i] for i in out if 0 <= i < len(toks) and i > 2).strip()


def main():
    toks, stoi = load_vocab()
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    ck_cfg = dict(blob["cfg"])
    p19_cfg = dict(ck_cfg)
    p19_cfg.update(P19_OVERRIDES)
    h_ck, canon_ck = cfg_hash(ck_cfg)
    h_19, canon_19 = cfg_hash(p19_cfg)

    # ---------- (1)(2) 默认行为 + 参数清单 ----------
    m_def, cfg_def, _, _, _ = build({})
    m_def.eval()
    m_deft, _, _, _, _ = build({"no_sea": False})   # 只为读 SeaCell 的默认开关
    state_mode_default = m_deft.sea_cells[0].state_mode
    persist_default = bool(m_deft.sea_cells[0].persist_state)
    affine_default = bool(m_deft.sea_cells[0].affine_state)

    m, cfg, blob2, miss, unexp = build(P19_OVERRIDES)
    m.eval()
    sd_keys = set(m.state_dict().keys())
    params = {}
    with torch.no_grad():
        for ci, c in enumerate(m.sea_cells):
            for nm in ("W_w.weight", "route_w.weight", "alpha", "log_lambda", "wo_r.weight"):
                mod = c
                for pt in nm.split("."):
                    mod = getattr(mod, pt)
                key = "cell%d.%s" % (ci, nm)
                params[key] = {
                    "shape": list(mod.shape),
                    "requires_grad": bool(mod.requires_grad),
                    "in_state_dict": ("layers.%d.sea.%s" % (
                        [i for i, l in enumerate(m.layers) if l.sea is c][0], nm)) in sd_keys,
                    "init_norm": round(float(mod.detach().norm()), 6)}
    a_vals = []
    for c in m.sea_cells:
        a_vals += [round(float(v), 6) for v in
                   torch.exp(-F.softplus(c.log_lambda)).detach().cpu()]

    # ---------- 老 ckpt 回归：默认 fixed_k / no_sea ----------
    blob3 = torch.load(CKPT, map_location=DEV, weights_only=False)
    m_old = SL.SODModel(SimpleNamespace(**blob3["cfg"])).to(DEV)
    m_old.load_state_dict(blob3["model"], strict=True)
    m_old.eval()
    q = "计算 3 + 4。只输出数字。"
    pred_old = gen(m_old, stoi, toks, q)
    items = [json.loads(x) for x in open(os.path.join(RUNS, "simple_train_p15.jsonl"),
                                        encoding="utf-8")][:20]
    ces = []
    with torch.no_grad():
        for it in items:
            p = encode(it["prompt"], stoi) + [2]
            a = encode(it["answer"], stoi) + [2]
            ids = torch.tensor([p + a], device=DEV)
            lab = torch.tensor([[-100] * len(p) + a], device=DEV)
            loss, _ = m_old(ids, lab)
            ces.append(float(loss))
    sea_keys_old = sum(1 for k in blob3["model"] if ".sea." in k)

    # 新模型（海流块随机初始化）在同一题上的输出，仅作对照
    pred_new = gen(m, stoi, toks, q)

    # ---------- (4) 单 chunk vs 跨 chunk 的 ∂S*/∂λ 恒等检查 ----------
    # 测试夹具：把 wo_r 设为非零（只看梯度是否可达，不是训练结果）
    with torch.no_grad():
        for c in m.sea_cells:
            c.wo_r.weight.normal_(0.0, 0.02)
    it = next(x for x in items
              if len(encode(x["prompt"], stoi)) + len(encode(x["answer"], stoi)) + 2 > 60)
    p = encode(it["prompt"], stoi) + [2]
    a = encode(it["answer"], stoi) + [2]
    ids = torch.tensor([p + a], device=DEV)
    lab = torch.tensor([[-100] * len(p) + a], device=DEV)

    def _grads(carry, split=50):
        m.zero_grad(set_to_none=True)
        if carry:
            lg1, s1 = m(ids[:, :split], None, state_in=None, return_state=True)
            lg2, _ = m(ids[:, split:], None, state_in=s1, return_state=True)
            logits = torch.cat([lg1, lg2], dim=1)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                   lab[:, 1:].reshape(-1), ignore_index=-100)
            nchunk = 2
        else:
            loss, _ = m(ids, lab)
            nchunk = 1
        loss.backward()
        g = {}
        for ci, c in enumerate(m.sea_cells):
            g["cell%d.log_lambda" % ci] = float(c.log_lambda.grad.norm())
            g["cell%d.W_w" % ci] = float(c.W_w.weight.grad.norm())
            g["cell%d.alpha" % ci] = float(c.alpha.grad.abs())
        return round(float(loss.detach()), 8), nchunk, g

    loss_nc, nchunk_nc, g_nc = _grads(False)
    loss_c, nchunk_c, g_c = _grads(True)

    # ---------- (3) 资产清单 ----------
    def rows(path):
        with open(path, encoding="utf-8") as f:
            return sum(1 for _ in f)

    grid = json.load(open(os.path.join(RUNS, "v2_p0_18_train_20k.json"), encoding="utf-8"))
    anchor = json.load(open(os.path.join(RUNS, "v2_p0_16a_anchor_testset.json"),
                            encoding="utf-8"))
    assets = {}
    for fn in ("v2_p0_15_insert_sup_ckpt_100000.pt",
               "v2_p0_16a_anchor_testset.json",
               "simple_train_p15.jsonl",
               "v2_p0_18_train_20k.json",
               "sod_v1_vocab.json"):
        path = os.path.join(RUNS, fn)
        assets[fn] = {"bytes": os.path.getsize(path), "sha256": sha256_file(path)}
    assets["simple_train_p15.jsonl"]["rows"] = rows(os.path.join(RUNS, "simple_train_p15.jsonl"))
    assets["v2_p0_16a_anchor_testset.json"]["tiers"] = anchor["filler_counts"]
    assets["v2_p0_16a_anchor_testset.json"]["samples"] = len(anchor["samples"])
    assets["v2_p0_18_train_20k.json"]["grid_cells"] = len(grid["grid_2to5"])
    assets["v2_p0_18_train_20k.json"]["factors"] = grid["factors"]
    assets["v2_p0_18_train_20k.json"]["note"] = "只读复用结构；P0.19 不覆盖该文件"

    out = {
        "experiment": "P0.19-0 预检（只读真实 ckpt，未训练）",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0], "torch": torch.__version__,
        "(1)_config": {
            "ckpt": os.path.basename(CKPT),
            "ckpt_step": blob.get("step"),
            "ckpt_cfg_sha256": h_ck,
            "p19_cfg_sha256": h_19,
            "p19_overrides": P19_OVERRIDES,
            "p19_cfg_canonical_json": canon_19,
            "state_mode_default": state_mode_default,
            "persist_state_default": persist_default,
            "affine_state_default": affine_default,
            "note": "不带 --state-mode 时 SeaCell 读默认 fixed_k，老 ckpt 行为不变",
            "old_ckpt_regression": {
                "prompt": q, "pred": pred_old, "expected": "7",
                "pass": pred_old == "7",
                "ce_first20_mean": round(sum(ces) / len(ces), 8),
                "sea_keys_in_ckpt": sea_keys_old,
                "new_affine_model_same_prompt": pred_new,
                "note": "新模型海流块为随机初始化，该 pred 仅对照、不算回归结果",
            },
        },
        "(2)_params": {
            "a_init_values": a_vals,
            "a_init_set": sorted(set(a_vals)),
            "a_init_note": "λ=0 -> a=exp(-softplus(0))=exp(-ln2)=0.5；非训练所得",
            "params": params,
            "missing_keys_on_init": miss,
            "unexpected_keys_on_init": unexp,
        },
        "(3)_assets": assets,
        "(4)_grad_identity": {
            "fixture": "wo_r 临时置为 N(0,0.02)（非训练结果，仅为让读出路径可导）",
            "single_chunk": {"loss": loss_nc, "n_chunks": nchunk_nc, "grad_norms": g_nc},
            "two_chunk_carry": {"loss": loss_c, "n_chunks": nchunk_c, "grad_norms": g_c},
            "claim": "单 chunk(S_prev=0) 时 S*=W_w·h+α·route 不含 a -> ∂S*/∂λ 恒 0；"
                     "跨 chunk 才有 λ 梯度 -> 训练必须切 chunk 才能测慢模态",
            "log_lambda_zero_single": all(abs(v) < 1e-9 for k, v in g_nc.items()
                                          if k.endswith("log_lambda")),
            "log_lambda_nonzero_carry": any(v > 1e-6 for k, v in g_c.items()
                                            if k.endswith("log_lambda")),
        },
        "cfg_def_effective": {k: v for k, v in sorted(cfg_def.__dict__.items())
                              if not k.startswith("_")},
    }
    json.dump(out, open(os.path.join(RUNS, "v2_p0_19_preflight.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({
        "cfg_sha256": h_19[:16], "state_mode_default": state_mode_default,
        "regression": pred_old, "ce20": out["(1)_config"]["old_ckpt_regression"]["ce_first20_mean"],
        "a_init": out["(2)_params"]["a_init_set"],
        "missing_keys": len(miss),
        "single_chunk_ll_grads": {k: v for k, v in g_nc.items() if k.endswith("log_lambda")},
        "carry_ll_grads": {k: v for k, v in g_c.items() if k.endswith("log_lambda")},
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
