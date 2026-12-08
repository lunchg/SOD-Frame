"""V2.0 · V 通路代码审计（只读：不训练、不改结构、不碰 test、不碰数据）。

回答两个问题：
  1) 0.25OC 里 `R_ctx = A_r · V` 的 V 到底来自 S_K 还是 H？是否偏离 P5d3c6 clean 协议
     （spec: `V_r = S_K @ W_v^r`）？
  2) 逐条列出所有 V 相关权重的 名字 / 输入 / 输出 / 参数量。

方法（全部是加载现成 ckpt 做前向 + 一次 backward，不优化任何参数）：
  A. 静态盘点：从 model.named_parameters() 拿维度和参数量；输入/输出按 sod_layer.py 源码标注。
  B. 状态消融（dev 24 条，两两配对）：真实 S_K / S_K 置零 / 换成下一条样本的 S_K，
     看 CE 与贪心输出怎么变 —— 直接回答"输出是否依赖 S_K"。
  C. 读出 V 源替换：把 readout 的 wv_r(S) 改成 wv_r(H)，看 CE 掉多少（clean 协议的代价）。
     自带自检：patch 打开但源仍用 S 时必须与 baseline 完全一致。
  D. V 系权重各自吃到的 CE 梯度（6 条 dev 累加），用来复核上一轮的 1:46-1:59。

写 runs/v2_v_channel_audit.json。
usage: python v2_v_channel_audit.py [ckpt]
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
from sod_layer import SeaCell           # noqa: E402

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RUNS, "v2gate_sk_500_last.pt")
OUT = os.path.join(RUNS, "v2_v_channel_audit.json")

N_CE = 24        # CE 消融用的 dev 条数
N_GRAD = 6       # 梯度归因用的 dev 条数


# ---------------------------------------------------------------- 静态盘点
def inventory(eng):
    """所有 V 相关权重：名字/形状/参数量 + 源码级输入输出标注。"""
    # 输入/输出来自 sod_layer.py 逐行阅读（行号见 note）
    static = {
        "wv_t": dict(input="H  [B,T,d_model]", output="Vt [B,T,d_state] -> tok（write 内）",
                     where="sod_layer.py:179 write()"),
        "wv_t_slot": dict(input="H  [B,T,d_model]",
                          output="Vn [B,slots,T,d_state] -> tok（write 内，每槽独立投影）",
                          where="sod_layer.py:167 write()"),
        "wv_slot": dict(input="S  [B,slots,d_state]（recur 的当前状态）",
                        output="V [B,slots,d_state] -> U = E·V（K 步更新内）",
                        where="sod_layer.py:224 recur()"),
        "wv_r": dict(input="S_K [B,slots,d_state]",
                     output="V_r [B,slots,d_state] -> R_ctx = A_r·V_r",
                     where="sod_layer.py:268 readout()"),
    }
    rows = []
    for name, p in eng.model.named_parameters():
        leaf = name.split(".")[-2] if name.endswith(".weight") else name.split(".")[-1]
        if not leaf.startswith("wv"):
            continue
        cell = name.split(".")[1]
        s = static.get(leaf, {})
        rows.append({
            "name": name,
            "module": leaf,
            "shape": list(p.shape),
            "params": int(p.numel()),
            "input": s.get("input"),
            "output": s.get("output"),
            "where": s.get("where"),
            "active_in_forward": not (leaf == "wv_t" and
                                      eng.model.sea_cells[0].wv_t_slot is not None),
        })
    cfg = eng.cfg
    wv_total = sum(r["params"] for r in rows)
    write_total = sum(p.numel() for n, p in eng.model.named_parameters() if ".sea." in n)
    return rows, {
        "wv_params_total": wv_total,
        "sea_params_total": write_total,
        "sea_blocks": len(eng.model.sea_cells),
        "wv_share_of_sea": round(wv_total / write_total, 4),
        "wv_t_slot_per_cell": int(cfg.slots * cfg.d_model * cfg.d_state),
        "config": {"d_model": cfg.d_model, "d_state": cfg.d_state,
                   "slots": cfg.slots, "K": cfg.K, "wv_slot_write": cfg.wv_slot_write},
    }


# ---------------------------------------------------------------- 前向工具
def sample_tensors(eng, row):
    p = eng.encode(row["prompt"]) + [2]
    a = eng.encode(row["answer"]) + [2]
    ids = torch.tensor([p + a], device="cuda")
    labels = torch.tensor([[-100] * len(p) + a], device="cuda")
    return ids, labels


def ce_of(eng, rows):
    s = 0.0
    with torch.no_grad():
        for r in rows:
            ids, labels = sample_tensors(eng, r)
            loss, _ = eng.model(ids, labels)
            s += float(loss)
    return s / len(rows)


def run_with_inject(eng, rows, states=None):
    """states: None=真实; 'zero'=置零; list[per_sample][per_cell]=注入该状态。"""
    orig = SeaCell.recur

    def patched(self, S0, collect=True):
        inj = getattr(self, "_inj", None)
        if inj is not None:
            if isinstance(inj, str) and inj == "zero":
                inj = torch.zeros_like(S0)
            return inj, [S0] * (self.K + 1)
        return orig(self, S0, collect)

    SeaCell.recur = patched
    try:
        vals = []
        with torch.no_grad():
            for i, r in enumerate(rows):
                for ci, c in enumerate(eng.model.sea_cells):
                    if states is None:
                        c._inj = None
                    elif isinstance(states, str):
                        c._inj = states
                    else:
                        c._inj = states[i][ci]
                ids, labels = sample_tensors(eng, r)
                loss, _ = eng.model(ids, labels)
                vals.append(float(loss))
        return sum(vals) / len(vals)
    finally:
        SeaCell.recur = orig
        for c in eng.model.sea_cells:
            c._inj = None


def collect_sK(eng, rows):
    """每条样本、每个 cell 的 S_K。"""
    outs = []
    with torch.no_grad():
        for r in rows:
            ids, _ = sample_tensors(eng, r)
            eng.model(ids)
            outs.append([c._saved["states"][-1].detach().clone() for c in eng.model.sea_cells])
    return outs


def patched_readout_ce(eng, rows, v_from_h=False):
    """读出 V 源替换：默认 wv_r(S_K)；v_from_h=True 时改走 H 的逐 token 槽投影。

    注意 wv_r 是 ds->ds（64x64），H 是 d_model(384)，所以「V 直接取 H」在维度上不可能：
    读出端的 V 通路物理上只吃 d_state 维。H 唯一能进读出的方式是用 write 端的
    wv_t_slot（d_model->ds）逐 token 投影，这里就按这个方式测。
    """
    orig = SeaCell.readout

    def patched(self, H, S):
        Qr = self.wq_r(H)
        A_r = torch.softmax(torch.einsum("btd,bnd->btn", Qr, S) * self.scale, dim=-1)
        if v_from_h:
            assert self.wv_t_slot is not None
            Vh = torch.einsum("btd,nde->btne", H, self.wv_t_slot)   # [B,T,slots,ds]
            Rm = torch.einsum("btn,btnd->btd", A_r, Vh)
        else:
            Rm = torch.einsum("btn,bnd->btd", A_r, self.wv_r(S))
        if self.training:
            with torch.no_grad():
                d = float(getattr(self, "r_ema_decay", 0.99))
                self.r_mean_ema.mul_(d).add_((1.0 - d) * Rm.detach().mean(dim=(0, 1)))
        Rm = Rm - self.r_mean_ema.to(Rm.dtype)
        R = self.rmsnorm_R(self.wo_r(Rm)) * self.s_R
        self._saved["A_r"] = A_r
        self._saved["R_mid"] = Rm
        self._saved["S"] = S
        self._saved["R_state"] = Rm.mean(dim=1)
        return R

    SeaCell.readout = patched
    try:
        return ce_of(eng, rows)
    finally:
        SeaCell.readout = orig


def norm_stats(eng, rows):
    """范数对比（cell0）。注意 wv_r 是 ds->ds，H 无法直接喂它（维度即证据）。"""
    acc = {"V_from_S_K": [], "V_from_H_via_wv_t_slot": [], "S_K": [], "H": [],
           "R_mid": [], "S0": []}
    with torch.no_grad():
        for r in rows:
            ids, _ = sample_tensors(eng, r)
            eng.model(ids)
            c = eng.model.sea_cells[0]
            H = c._saved.get("H_in")
            S = c._saved["states"][-1]
            if H is None:
                continue
            acc["V_from_S_K"].append(float(c.wv_r(S).norm()))
            Vh = torch.einsum("btd,nde->btne", H, c.wv_t_slot)
            acc["V_from_H_via_wv_t_slot"].append(float(Vh.norm()))
            acc["S_K"].append(float(S.norm()))
            acc["H"].append(float(H.norm()))
            acc["R_mid"].append(float(c._saved["R_mid"].norm()))
            acc["S0"].append(float(c._saved["states"][0].norm()))
    return {k: round(sum(v) / len(v), 4) if v else None for k, v in acc.items()}


def grad_attribution(eng, rows):
    """只对 CE backward，量 V/write 系权重的梯度范数（6 条 dev 累加）。"""
    eng.model.train()
    for p in eng.model.parameters():
        p.grad = None
    for r in rows:
        ids, labels = sample_tensors(eng, r)
        loss, _ = eng.model(ids, labels)
        loss.backward()
    out = {}
    for name, p in eng.model.named_parameters():
        if ".sea." not in name or "layers.2." not in name:
            continue
        if p.grad is None:
            continue
        leaf = name.replace("layers.2.sea.", "")
        if not any(k in leaf for k in ("wv", "wq", "wk", "wo_r", "w_bias", "q_slot")):
            continue
        out[leaf] = round(float(p.grad.norm()) / len(rows), 6)
    eng.model.zero_grad(set_to_none=True)
    eng.model.eval()
    return out


def main():
    if not os.path.exists(CKPT):
        raise SystemExit("missing checkpoint: %s" % CKPT)
    eng = D.Engine(CKPT)
    dev = D.load(os.path.join(RUNS, "simple_dev.jsonl"))[:N_CE]

    # SeaCell 需要把 H 存下来供范数统计（原代码不存 H 输入）
    orig_forward = SeaCell.forward

    def forward_keep_h(self, H):
        self._saved["H_in"] = H.detach()
        return orig_forward(self, H)

    SeaCell.forward = forward_keep_h

    try:
        rows, inv_meta = inventory(eng)
        print("== A. inventory: %d V weights, %d params (%.1f%% of sea)"
              % (len(rows), inv_meta["wv_params_total"],
                 100.0 * inv_meta["wv_share_of_sea"]))

        print("== B. state ablation (%d dev)" % N_CE)
        base = ce_of(eng, dev)
        sks = collect_sK(eng, dev)
        zero_ce = run_with_inject(eng, dev, "zero")
        swap_states = [sks[(i + 1) % len(sks)] for i in range(len(sks))]
        swap_ce = run_with_inject(eng, dev, swap_states)
        print("   baseline CE %.4f | S_K=0 CE %.4f | S_K<-next CE %.4f"
              % (base, zero_ce, swap_ce))

        print("== C. readout V source")
        self_ce = patched_readout_ce(eng, dev, v_from_h=False)
        h_ce = patched_readout_ce(eng, dev, v_from_h=True)
        print("   V=S_K (self-check) %.4f | V=H via wv_t_slot %.4f" % (self_ce, h_ce))

        print("== D. norms / gradients")
        norms = norm_stats(eng, dev)
        print("   ", norms)
        grads = grad_attribution(eng, dev[:N_GRAD])
        wq = grads.get("wq_t.0.weight")
        wv_slot = grads.get("wv_t_slot")
        wv_r = grads.get("wv_r.weight")
        wv_t = grads.get("wv_t.weight")
        print("   CE grads:", json.dumps(grads, ensure_ascii=False))
    finally:
        SeaCell.forward = orig_forward

    # ---- 判定：源码事实 + 实测 ----
    facts = {
        "readout_V_source": "S_K",
        "readout_evidence": "sod_layer.py:268  Rm = einsum(A_r, self.wv_r(S))；S 是 recur() 的末状态 S_K",
        "clean_spec": "runs/p5d3c3_spec.md:13  V_r = S_K @ W_v^r",
        "deviation": "无——读出端的 V 确实来自 S_K，clean 协议被保留",
        "but": [
            "write 端 wv_t_slot 的输入是 H（sod_layer.py:167），S0 的槽内容由 H 直投决定",
            "tok 只有一条出口：S0 = A·tok（sod_layer.py:176/188），不进残差流；tok 无旁路",
            "S_K 的唯一前向出口就是 readout 的 V（原代码里 S 只喂 wv_r 与 Qr 打分）",
            "真正的『不需要 S』的旁路是残差本身：forward 返回 H + gate·R（sod_layer.py:299），"
            "LM head 读 H，gate 可以低到 0.02 而不被惩罚",
        ],
    }

    dep = {
        "ce_baseline": round(base, 4),
        "ce_state_zeroed": round(zero_ce, 4),
        "ce_state_swapped": round(swap_ce, 4),
        "delta_zero": round(zero_ce - base, 4),
        "delta_swap": round(swap_ce - base, 4),
        "reading": ("S_K 置零/换源后 CE 涨得越多，说明输出越依赖状态；"
                    "delta 接近 0 = 模型可以不用状态出答案"),
    }

    verdict = {
        "is_already_wv_r_sK": True,
        "v_path_count": 4,
        "h_direct_v_paths": ["wv_t_slot (write, H->tok)", "wv_t (write, H->tok; 被 wv_t_slot 覆盖后未启用)"],
        "branch_per_user_plan": "若已经是 wv_r(S_K) 但梯度仍走 V -> B 不够，报『S_K 本身没编码』，下一步上 C",
    }

    out = {
        "experiment": "V2.0 · V 通路代码审计（只读，不训练）",
        "ckpt": os.path.basename(CKPT), "step": eng.step, "dev_samples": N_CE,
        "note": "只做前向消融与一次 CE backward；不优化参数、不写权重、不碰 test",
        "code_facts": facts,
        "inventory": rows,
        "inventory_meta": inv_meta,
        "state_dependence": dep,
        "readout_v_source_swap": {
            "ce_v_from_sK_selfcheck": round(self_ce, 4),
            "ce_v_from_H": round(h_ce, 4),
            "delta": round(h_ce - self_ce, 4),
            "selfcheck_matches_baseline": abs(self_ce - base) < 1e-6,
        },
        "norms": norms,
        "ce_grad_norms": grads,
        "grad_ratio": {
            "wq_over_wv_t_slot": (round(wq / wv_slot, 4) if wq and wv_slot else None),
            "wv_r_over_wq": (round(wv_r / wq, 4) if wq and wv_r else None),
        },
        "verdict": verdict,
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("written", OUT)
    print(json.dumps({"verdict": verdict, "state_dependence": dep,
                      "readout_v_source_swap": out["readout_v_source_swap"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
