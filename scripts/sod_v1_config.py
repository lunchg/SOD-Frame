"""SOD V1.0 DT · 0.25OC / 0.5OC configuration presets.

解释 A：Transformer 主干（Embedding / Attention / FFN / RMSNorm / LM Head 全保留）
        + 海流块每 sea_every_n 层插一个。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class SODConfig:
    # backbone
    vocab_size: int = 151665
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ffn_mult: int = 4
    # sea block
    d_state: int = 64
    slots: int = 4
    K: int = 4
    sea_every_n: int = 3          # insert a sea block every N layers
    write_hidden: int = 0         # P5d3c10: >0 -> token_soft wq_t/wk_t become d -> write_hidden
                                  # -> d_state (GELU, no LayerNorm); 0 keeps the P3b single layer
    attn_temp: float = 0.0        # P5d3c10 方案C: >0 -> cosine attention (L2-normalised Q,K)
                                  # with this temperature for the token softmax.
                                  # Diagnosed: 1/sqrt(d_state) leaves logits std ~0.005,
                                  # i.e. both softmaxes are numerically uniform.
    attn_temp_slot: float = 0.0   # >0 -> separate temperature for the slot softmax
                                  # (0 = use attn_temp)
    q_slot_std: float = 0.02      # scale of the per-slot query at init; 0.02 leaves q_slot ~16%
                                  # of ||w_bias(H.mean)||, so all slots share one direction
    q_slot_init: str = "randn"    # "orthogonal" -> mutually orthogonal slot queries
    w_bias_zero_init: bool = False  # w_bias adds a *slot-independent* offset to every query;
                                    # starting it at 0 keeps the slots distinct early
    wv_slot_write: bool = False   # 方案D: slot-specific write value projection [slots, d, d_state].
                                  # The shared wv_t makes every slot a weighted mean inside ONE
                                  # projection space; the update block already uses slot-specific
                                  # QKV, so this is the same idea on the write side.
    u_center: bool = False        # 方案E: centre U over slots (U -= mean_slots U) so the update
                                  # propagates only the *deviation* between slots.  Measured on the
                                  # D2000 ckpt: each update step adds a cross-sample common
                                  # component (M1 0.833 -> 0.912 over K=4), not e_id.
    u_center_norm: bool = False   # 方案E2: after centring, rescale U to the state's own norm so
                                  # the deviation is injected at full strength (plain centring
                                  # just weakens the update: K_rel 0.86 -> 0.21)
    # training
    grad_checkpoint: bool = True
    ssp_streaming: bool = False   # 0.25OC: full residency, no streaming offload
    # loss weights (P5c recipe)
    lambda_write: float = 0.5
    write_thr: float = 0.3
    ent_target: float = 1.95
    lambda_div: float = 0.1
    lambda_rank: float = 0.05
    # readout (P5d3c6_clean protocol)
    readout_normR: bool = True
    r_center: bool = True
    r_ema_decay: float = 0.99     # readout centring EMA; 0.99 ~ 100-step time constant.
                                  # Diagnostic knob: a lagging centring term is one candidate
                                  # for the slow regime flips of S0/S8 cross-sample cos.
    alpha_r_init: float = 0.0     # readout gate init: gate = sigmoid(alpha_r).
                                  # MEASURED (loop.8): at the old default -4 the gate is
                                  # 0.018 and the whole sea branch contributes 0.035 at
                                  # most to the logits -- i.e. the branch is effectively
                                  # absent, and no state_in can change an answer. At 0 the
                                  # gate is 0.5 and the same state moves logits by 1.01
                                  # (argmax actually changes). Set -4 to get the old
                                  # "effectively bypassed" behaviour back.
                                  # History: P5d3c12 called -4 a gate fix, on G·4800.
    # P5d3c6 zero-initialised wo_r on purpose, making the sea branch a strict no-op
    # so the leak gate could measure a difference. It was never switched back, and
    # the measured consequence is: R == 0 exactly, delta == 0.0 at every gate value,
    # and max|dlogit| == 0.0 for ANY state_in (loop.2 / loop.4). Default is now a
    # scaled random init; set wo_r_zero_init=True to restore the old silent no-op.
    wo_r_zero_init: bool = False
    wo_r_init_std: float = 0.02
    aux_state: bool = False       # P5d3c5-style auxiliary state head (training only):
                                  # w_lm_state(R_state) -> CE against the answer positions.
                                  # Gives the state a direct gradient that does not pass the gate.
                                  # Dropped at inference.
    aux_state_src: str = "r_state"  # aux head input: "r_state" = mean_t(R_mid) (read path) or
                                    # "s_k" = S_K.mean(dim=slot) (write path -> wq_t/wk_t)
    aux_s0: bool = False          # 做法 2: extra bypass head on S0 (write output, before the
                                  # K-step recurrence) -> CE on the answer, weight lambda_s0
    # ---- position encoding (V2.0) ----
    # 当前基底原本【没有任何位置编码】（SODModel.forward 只有 emb(ids)，SelfAttention 只有
    # causal mask）。L1 审计发现这是长上下文与生成质量的共同瓶颈。
    # rope_theta 是 L1 的唯一例外：位置编码是"补基础组件"，不重训则位置参数无意义。
    rope_theta: float = 0.0       # <=0 关闭（保持原基底）；10000 为 Llama 式标准 RoPE
    # ---- P0 对照实验：去掉海流分支 ----
    # True -> 每个 SODLayer 都不插 SeaCell，退化为纯 Transformer（同样的 Attention + FFN）。
    # 用来分离「sea 分支是否有害」这个变量。
    no_sea: bool = False
    # ---- 海流状态算子开关 ----
    # 这些开关原来只存在于实验脚本里（`setattr(cfg, k, v)` 或 SimpleNamespace），
    # sod_layer 靠 `getattr(cfg, k, default)` 取值，所以 `asdict(cfg)` 存出来的配置
    # 完全不含它们：同一份 checkpoint 换脚本复跑时，可能悄悄从「矩阵海 + 因果写入」
    # 变成「向量海 + chunk 池化」，而存档里的 cfg 看不出来。实测（修复前）：
    # asdict(SODConfig()) 的 36 个键里 0 个命中这 9 个开关。
    #
    # 默认值全部是「关 / 旧行为」，所以补字段本身不改变任何既有跑法的语义：
    # 训练脚本用 setattr 覆盖它们的写法继续有效。
    persist_state: bool = False   # 跨 chunk 持续状态 S0 = a⊙S_prev + write(H_chunk)
    affine_state: bool = False    # 仿射不动点算子（需 persist_state；matrix_sea 需要它）
    causal_write: bool = False    # 逐 token 因果写入 h_t = mean(H[0..t])
    matrix_sea: bool = False      # 状态 [n,ds] -> [n,ds,ds]，写 v⊗k，读 M@q
                                  # （需 affine_state=True 且 causal_write=True，
                                  #   否则 sod_layer 直接 SystemExit，不退化为向量海）
    write_mode: str = "mean"      # 矩阵写入内容："mean"（累积均值）/ "inst"（瞬时 H_t）
                                  # / "diff"（H_t - H_{t-1}）
    readout: str = "inverse"      # 矩阵读出 "inverse"（M@q，依赖 G 可逆）/ "orth"
                                  # （Hadamard 码相关读出，不求逆）
    readout_reverse: bool = False # 矩阵读出用 Mᵀ@q 代替 M@q；只在 readout="inverse"
                                  # 时有效，向量/矩阵状态路径上没有矩阵可转置，是 no-op
    state_mode: str = "fixed_k"   # "fixed_k"（K 步递推）/ "converge"（阻尼 Picard 到不动点）
                                  # / "closed_form"（未推导 -> NotImplementedError）
    # 旧开关，只作为 state_mode 为 None 时的回退（sod_layer 仍按 getattr 读取为 True）：
    # recompute_on=False 曾被解释成「解析极限 = 一次求值」，P0.18 已判定它不是解析极限，
    # 现在映射为 state_mode="closed_form"。这里保持 True（旧默认），不改变既有语义。
    recompute_on: bool = True
    a_init: float = 0.999         # 衰减初值：a = 0.999 -> 半衰期 693 token。历史值是 0.5
                                  # （半衰期 1 token，a^256 在 fp32 下溢为 0）；设 0.5
                                  # 可复现旧行为


PRESETS = {
    "0.25oc": SODConfig(d_model=384, n_layers=6, n_heads=6, d_state=64, slots=4, K=4,
                        sea_every_n=3),
    "0.5oc": SODConfig(d_model=512, n_layers=8, n_heads=8, d_state=96, slots=6, K=4,
                       sea_every_n=3),
    # 1.0OC-lite（2026-11-30 用户拍板）：只放大宽度（d_model/d_state/slots），
    # 层数保持 8 不变 —— 先验证「宽度够不够」，再验证「深度够不够」。
    # 显存预期 1.2-1.5GB；不直接等比放层数。
    "1.0oc_lite": SODConfig(d_model=768, n_layers=8, n_heads=12, d_state=128, slots=8, K=4,
                            sea_every_n=3),
}


def get_config(name: str = "0.25oc") -> SODConfig:
    if name not in PRESETS:
        raise ValueError("unknown preset %r (have %s)" % (name, list(PRESETS)))
    return PRESETS[name]


def describe(name: str = "0.25oc") -> dict:
    c = get_config(name)
    return {"preset": name, **asdict(c),
            "sea_blocks": len(range(c.sea_every_n - 1, c.n_layers, c.sea_every_n))}


if __name__ == "__main__":
    import json
    print(json.dumps(describe("0.25oc"), ensure_ascii=False, indent=2))
