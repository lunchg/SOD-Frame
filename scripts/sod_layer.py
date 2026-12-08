"""SOD V1.0 DT layer stack (0.25OC): Transformer backbone + native sea blocks.

Reuses the P5c/P5d3c6 findings:
  write   : token_soft (cross-attention over token reps), slot queries + input bias
  update  : slot-specific QKV + RMSNorm + multiplicative identity gate + rotation variant B
  bandwidth: full softmax E over slots (no pruning / no top-k)
  readout : A_r slot selection + wv_r(S_K) value path -> R -> residual (clean protocol:
            no beta*R_state, no S_pool query segment)
  losses  : all-level L_write (lambda .5), attention entropy target 1.95, L_div .1
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from sod_v1_config import SODConfig


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(v + self.eps)).to(x.dtype) * self.w


class SelfAttention(nn.Module):
    def __init__(self, d, n_heads, rope_theta=0.0):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.dh = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        # ---- RoPE (L1 例外：补基础组件，不重训则位置参数无意义) ----
        # rope_theta <= 0 关闭；>0 时在 Q/K 上施加标准旋转位置编码（相邻偶数/奇数维成对旋转）
        self.rope_theta = float(rope_theta or 0.0)
        if self.rope_theta > 0:
            assert self.dh % 2 == 0, "RoPE needs an even head dim, got %d" % self.dh
            inv = 1.0 / (self.rope_theta ** (torch.arange(0, self.dh, 2).float() / self.dh))
            self.register_buffer("rope_inv_freq", inv, persistent=False)

    def _rope(self, x, offset=0):
        """x: [B, h, T, dh] -> 按绝对位置 offset..offset+T-1 旋转。"""
        T = x.shape[-2]
        pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.rope_inv_freq.to(torch.float32))     # [T, dh/2]
        cos = freqs.cos().to(x.dtype)[None, None, :, :]                    # [1,1,T,dh/2]
        sin = freqs.sin().to(x.dtype)[None, None, :, :]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        r1 = x1 * cos - x2 * sin
        r2 = x1 * sin + x2 * cos
        return torch.stack([r1, r2], dim=-1).flatten(-2)

    def forward(self, x, causal=True):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        if self.rope_theta > 0:
            q = self._rope(q)
            k = self._rope(k)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
            att = att.masked_fill(mask, float("-inf"))
        att = att.softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(y)


class FFN(nn.Module):
    def __init__(self, d, mult=4):
        super().__init__()
        self.fc1 = nn.Linear(d, mult * d, bias=False)
        self.fc2 = nn.Linear(mult * d, d, bias=False)

    def forward(self, x):
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


# ---- P0.16A：槽精度分档（fake quant，训练时模拟存储精度）----
# P0.16A-fix: torch.round and torch.sign both have a zero derivative, so the
# int4 and 1-bit branches of slot_quant returned a tensor that was numerically
# a quantised state but, as far as autograd was concerned, a CONSTANT. Measured
# before the fix on x = randn(2,16,requires_grad=True):
#     int4  grad|sum| = 0.0000 (nonzero frac 0.0)
#     1bit  grad|sum| = 0.0000 (nonzero frac 0.0)
#     fp16  grad|sum| = 39.0006
# i.e. turning on int4 precision silently cut the upstream parameters off from
# the loss entirely. The straight-through estimator keeps the forward values
# identical (the quantisation error is untouched) and only replaces the
# backward derivative with the identity inside the representable range.
def _round_ste(x):
    """round() with d/dx == 1 (straight-through)."""
    return x + (torch.round(x) - x).detach()


def _sign_ste(x):
    """sign() with d/dx == 1 (straight-through)."""
    return x + (torch.sign(x) - x).detach()


def _fake_quant_int4(x):
    """per-slot symmetric absmax int4（-8..7），沿最后一维（d_state）求 scale。"""
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(_round_ste(x / scale), -8.0, 7.0)
    return q * scale


def _fake_quant_1bit(x):
    """per-slot 1-bit：符号 × 平均幅度。"""
    scale = x.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    return _sign_ste(x) * scale


def slot_quant(x, mode):
    """按槽精度对状态做 fake quant；none 原样返回。"""
    if mode == "int4":
        return _fake_quant_int4(x)
    if mode == "1bit":
        return _fake_quant_1bit(x)
    if mode == "fp16":
        return x.to(torch.float16).to(x.dtype)
    return x



def hadamard_matrix(n):
    """P0.39：Sylvester 构造的 Hadamard 矩阵 [n,n]，±1、行行正交（n 需为 2 的幂）。"""
    if n & (n - 1):
        raise ValueError("Hadamard 需要 2 的幂，得到 %d" % n)
    H = torch.tensor([[1.0]])
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


class SeaCell(nn.Module):
    """One sea block: token_soft write -> K recurrence steps -> A_r/wv_r readout."""

    def __init__(self, cfg: SODConfig):
        super().__init__()
        d, ds, n, K = cfg.d_model, cfg.d_state, cfg.slots, cfg.K
        self.d, self.ds, self.n, self.K = d, ds, n, K
        self.scale = 1.0 / math.sqrt(ds)
        # write (token_soft)
        # P5d3c10 方案A: widen the q/k projections to two layers d -> h -> ds (GELU, no LayerNorm).
        # The single 384->64 layer collapsed the 4 slots onto one direction (rank(S0)=1 over 4800
        # steps, unchanged by input noise). wv_t is intentionally left single-layer (one variable).
        h = int(getattr(cfg, "write_hidden", 0) or 0)
        self.write_hidden = h
        if h > 0:
            self.wq_t = nn.Sequential(nn.Linear(d, h, bias=False), nn.GELU(),
                                      nn.Linear(h, ds, bias=False))
            self.wk_t = nn.Sequential(nn.Linear(d, h, bias=False), nn.GELU(),
                                      nn.Linear(h, ds, bias=False))
        else:
            self.wq_t = nn.Linear(d, ds, bias=False)
            self.wk_t = nn.Linear(d, ds, bias=False)
        self.wv_t = nn.Linear(d, ds, bias=False)
        self.wv_t_slot = None
        if getattr(cfg, "wv_slot_write", False):
            # 方案D: slot-specific write values, mirroring the slot-specific QKV of the update block
            self.wv_t_slot = nn.Parameter(torch.empty(n, d, ds))
            nn.init.kaiming_uniform_(self.wv_t_slot, a=math.sqrt(5))
        self.q_slot = nn.Parameter(torch.empty(n, ds))
        if str(getattr(cfg, "q_slot_init", "randn")) == "orthogonal":
            nn.init.orthogonal_(self.q_slot)          # rows mutually orthonormal
            with torch.no_grad():
                self.q_slot.mul_(float(getattr(cfg, "q_slot_std", 0.02)))
        else:
            with torch.no_grad():
                self.q_slot.normal_(0.0, float(getattr(cfg, "q_slot_std", 0.02)))
        self.w_bias = nn.Linear(d, ds, bias=False)
        if getattr(cfg, "w_bias_zero_init", False):
            nn.init.zeros_(self.w_bias.weight)
        # update (slot-specific QKV + RMSNorm + identity gate + rotation B)
        self.wq_slot = nn.Parameter(torch.empty(n, ds, ds))
        self.wk_slot = nn.Parameter(torch.empty(n, ds, ds))
        self.wv_slot = nn.Parameter(torch.empty(n, ds, ds))
        for w in (self.wq_slot, self.wk_slot, self.wv_slot):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.wg = nn.Linear(2 * ds, ds, bias=True)
        self.norm = RMSNorm(ds)
        self.e_id = nn.Parameter(torch.randn(n, ds) * 0.02)
        # rotation variant B: 2D plane rotation angle from (S, U)
        self.rot = nn.Linear(2 * ds, ds // 2)
        # readout (clean protocol)
        self.wq_r = nn.Linear(d, ds, bias=False)
        self.wv_r = nn.Linear(ds, ds, bias=False)
        self.wo_r = nn.Linear(ds, d, bias=False)
        # P5d3c6 used a zero init here on purpose: it made the sea branch a strict
        # no-op so the leak gate could measure a *difference*. It was never turned
        # back on, and the consequence is measured: R == 0 exactly, delta == 0.0 at
        # every gate value, and max|dlogit| == 0.0 for any state_in (loop.2/loop.4).
        # Default is now a scaled random init; set cfg.wo_r_zero_init=True to get the
        # old (silent no-op) behaviour back, e.g. for the leak gate.
        if bool(getattr(cfg, "wo_r_zero_init", False)):
            nn.init.zeros_(self.wo_r.weight)
        else:
            nn.init.normal_(self.wo_r.weight, std=float(getattr(cfg, "wo_r_init_std", 0.02)))
        self.alpha_r = nn.Parameter(torch.tensor(float(getattr(cfg, "alpha_r_init", -4.0))))
        self.w_lm_state = None
        if getattr(cfg, "aux_state", False):
            # P5d3c5 auxiliary head: training-only, discarded at inference
            self.w_lm_state = nn.Linear(ds, int(cfg.vocab_size), bias=False)
        self.w_lm_s0 = None
        if getattr(cfg, "aux_s0", False):
            # 做法 2: bypass head straight on S0 (no recurrence, no gate, no readout)
            self.w_lm_s0 = nn.Linear(ds, int(cfg.vocab_size), bias=False)
        self.h_noise_std = 0.0          # P3b: training-time noise on the token_soft input
        # V3.0 组件②：OC→OC 直连。state_direct=True 时，本块初始态由上一块终态经
        # 64->64 投影得到（跳过 H），而不是由 write(H) 重新写一次。
        self.state_direct = bool(getattr(cfg, "state_direct", False))
        # V3.0 组件② 重新设计（P0.15 任务 B）：state_direct_mode
        #   "full"（默认，向后兼容）  : 64 -> 64 全投影
        #   "lowrank"                 : 64 -> r -> 64 低秩瓶颈（默认 r=8），中间激活 1/8
        #   "slots_only"              : 只在 slots 轴混叠（[slots,slots]），不碰 d_state
        #   "identity"                : 直接引用上一块终态（对照组，零投影）
        self.state_direct_mode = str(getattr(cfg, "state_direct_mode",
                                             "") or "full")
        if self.state_direct:
            mode = self.state_direct_mode
            if mode == "lowrank":
                r = int(getattr(cfg, "state_direct_rank", 8) or 8)
                self.oc_proj_down = nn.Linear(ds, r, bias=False)
                self.oc_proj_up = nn.Linear(r, ds, bias=False)
            elif mode == "slots_only":
                # 只学「哪个 slot 搬到哪个 slot」的 [slots, slots] 混叠矩阵
                w = torch.eye(n) + 0.02 * torch.randn(n, n)
                self.oc_proj_slots = nn.Parameter(w)
            elif mode == "identity":
                pass
            else:
                self.oc_proj = nn.Linear(ds, ds, bias=False)
        self.attn_temp = float(getattr(cfg, "attn_temp", 0.0) or 0.0)   # P5d3c10 方案C
        self.attn_temp_slot = float(getattr(cfg, "attn_temp_slot", 0.0) or 0.0)
        # ---- P0.16A：选择性写入 + 槽精度分档（默认全关，向后兼容）----
        self.selective_write = bool(getattr(cfg, "selective_write", False))
        self.anchor_slots = int(getattr(cfg, "anchor_slots", 0) or 0)
        self.anchor_precision = str(getattr(cfg, "anchor_precision", "fp16") or "fp16")
        self.work_precision = str(getattr(cfg, "work_precision", "none") or "none")
        self.overwrite_rule = str(getattr(cfg, "overwrite_rule", "none") or "none")
        # ---- P0.17：跨 chunk 持续状态（默认关；只做可行性接线，未训练）----
        #   S0 = exp(-softplus(log_lambda)) * S_prev + write(H_chunk)
        #   recompute_on=False 时跳过 K 步递推（解析极限 = 一次求值）
        self.persist_state = bool(getattr(cfg, "persist_state", False))
        # P0.18：开关语义修正
        #   state_mode="fixed_k"     -> 旧的固定 K 步（P0.17 遗留，不算解析极限）
        #   state_mode="converge"    -> 真循环到不动点（on）
        #   state_mode="closed_form" -> 闭式 S*（off；未推导出来 -> 显式 NotImplemented）
        _mode = getattr(cfg, "state_mode", None)
        if _mode is None:
            # 旧 cfg.recompute_on=False 不再被解释为「解析极限」，而是「闭式未实现」
            _mode = "closed_form" if not bool(getattr(cfg, "recompute_on", True)) else "fixed_k"
        self.state_mode = str(_mode)
        self.recompute_on = bool(getattr(cfg, "recompute_on", True))
        self.state_tol = float(getattr(cfg, "state_tol", 1e-4))
        self.max_state_iters = int(getattr(cfg, "max_state_iters", 32))
        # P0.18-Gate：阻尼 Picard 迭代（不动点不变；只在 converge 生效）
        self.state_damping = float(getattr(cfg, "state_damping", 0.2))
        # ---- P0.20：a 的参数化 ----
        #   "softplus"（旧/默认）: a = exp(-softplus(log_lambda))，λ 初值 0 -> a=0.5
        #   "logit"（新）        : a = sigmoid(a_logit)，a_logit 初值 0 -> a=0.5
        # 两者在 a=0.5 处逐元素可映射：a_logit = log(a/(1-a))；换算子不改 S* 语义。
        self.a_param = str(getattr(cfg, "a_param", "softplus") or "softplus")
        if self.persist_state:
            # THE DECAY INITIALISATION SETS THE MEMORY WINDOW, and it was effectively zero.
            # softplus(0) = ln 2, so a = exp(-ln 2) = 0.5: a half-life of ONE token, and
            # a^256 underflows to exactly 0.0 in fp32. Measured. That makes every claim of
            # the form "the state cannot hold content" partly a statement about this line:
            # with a 1-token half-life there is nothing to hold.
            #
            # a_init=0.999 gives a 693-token half-life (the value oc_mem.py already uses as
            # DEFAULT_ALPHA), which is the regime the architecture is supposed to be in.
            # Set a_init=0.5 to restore the old behaviour for comparison.
            a_init = float(getattr(cfg, "a_init", 0.999))
            a_init = min(max(a_init, 1e-4), 0.99999)
            if self.a_param == "logit":
                import math as _m
                z = _m.log(a_init / (1.0 - a_init))
                self.a_logit = nn.Parameter(torch.full((n,), z))
            else:
                # a = exp(-softplus(lam))  =>  softplus(lam) = -ln a  =>  lam = log(expm1(-ln a))
                import math as _m
                target = -_m.log(a_init)
                lam = _m.log(_m.expm1(target)) if target > 1e-6 else -20.0
                self.log_lambda = nn.Parameter(torch.full((n,), lam))
            self._persist_in = None
            self._persist_out = None
        # P0.18-Gate-B：仿射不动点算子（默认关）
        #   F(S) = a ⊙ S + b,  a = exp(-softplus(λ)),  b = (1-a)⊙(a⊙S_prev + W_w·h + α·route)
        #   不动点 S* = a⊙S_prev + W_w·h + α·route（闭式）；Lipschitz = max(a) < 1
        self.affine_state = bool(getattr(cfg, "affine_state", False))
        # P0.19 关断对照：覆盖状态只前向（detach），写参数收不到梯度
        self.detach_state = bool(getattr(cfg, "detach_state", False))
        # P0.21：因果写入（默认关）。True 时 h_t = mean(H[0..t])（chunk 内已见 token），
        # 修掉 h=mean(H_chunk) 把答案 token 池化进同一 chunk 的泄漏。
        self.causal_write = bool(getattr(cfg, "causal_write", False))
        if self.affine_state:
            self.W_w = nn.Linear(d, ds, bias=False)
            nn.init.normal_(self.W_w.weight, std=0.02)
            self.route_w = nn.Linear(d, n, bias=False)
            nn.init.normal_(self.route_w.weight, std=0.02)
            self.alpha = nn.Parameter(torch.tensor(0.1))
        # P0.24：角色绑定写入（默认关）。R 是 [n_slot, ds] 的 Rademacher(±1) 角色表，
        # 注册为 buffer（不训练）；写入变成 role ⊙ u + α·r，槽间差异不再只是标量幅度，
        # 从而把 rank(S) 从 span{u, 1}（rank 2）张开到更多方向。
        self.role_binding = bool(getattr(cfg, "role_binding", False))
        # P0.26：矩阵海（默认关）。状态 [n,ds] -> [n,ds,ds]，写入改为外积 v⊗k，读出改用 M@q。
        # 必须配合角色表 R 把 n 个槽分开（否则四槽是同一张外积）。
        self.matrix_sea = bool(getattr(cfg, "matrix_sea", False))
        # P0.27：矩阵写入的内容取法（mean=累积均值 / inst=瞬时 H_t / diff=H_t−H_{t-1}）
        self.write_mode = str(getattr(cfg, "write_mode", "mean") or "mean")
        # P0.39：读出模式 inverse（现状，依赖 G 可逆）/ orth（Hadamard 码 + 相关，不求逆）
        self.readout_mode = str(getattr(cfg, "readout", "inverse") or "inverse")
        if self.matrix_sea and self.readout_mode == "orth":
            self.register_buffer("H_code", hadamard_matrix(ds))
        # P0.27: transpose the readout (`M^T q` instead of `M q`). It used to be read
        # here and never used again, so the flag was a no-op: measured max|dlogit|
        # between readout_reverse False and True on the same weights = 0.0. Implemented
        # in the matrix-sea readout below (the only shape where M^T is a different map);
        # on the vector/matrix-state readouts there is no matrix to transpose, so the
        # flag is a no-op there by construction and the cell records that in `_saved`.
        self.readout_reverse = bool(getattr(cfg, "readout_reverse", False))
        if self.matrix_sea:
            if not self.affine_state:
                raise SystemExit("--matrix-sea 需要 --affine-state")
            # The entire matrix-sea implementation (Wd, Vout, Mt, the S_prev decay) lives
            # inside `if self.causal_write:`; the else branch is the old vector path. With
            # causal_write off, matrix_sea=True therefore produced a state of shape
            # [B, n, ds] instead of [B, n, ds, ds] -- measured -- while the flag and the W_k
            # weight were still present, so the log said "matrix_sea" and the model was a
            # vector sea. Refuse instead of degrading.
            if not self.causal_write:
                raise SystemExit("--matrix-sea 需要 --causal-write（否则静默退化为向量海）")
            self.W_k = nn.Linear(d, ds, bias=False)
            nn.init.normal_(self.W_k.weight, std=0.02)
            if not hasattr(self, "R"):
                _R = torch.randint(0, 2, (n, ds), dtype=torch.float32) * 2.0 - 1.0
                self.register_buffer("R", _R)
        if self.role_binding and not hasattr(self, "R"):
            _R = torch.randint(0, 2, (n, ds), dtype=torch.float32) * 2.0 - 1.0
            self.register_buffer("R", _R)
        if self.selective_write:
            # v_t = sigmoid(W_v · h_t)，<0.5 的 token 不参与写
            self.w_v = nn.Linear(d, 1, bias=True)
            nn.init.normal_(self.w_v.weight, std=0.02)
            nn.init.zeros_(self.w_v.bias)
        self.u_center = bool(getattr(cfg, "u_center", False))
        self.u_norm = bool(getattr(cfg, "u_center_norm", False))
        self.diag = False               # P5d3c10: record attention geometry only when probing.
                                        # float() on a tensor costs a device sync; doing it on every
                                        # training forward made a step ~4x slower.
        self.rmsnorm_R = RMSNorm(d)
        self.s_R = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("r_mean_ema", torch.zeros(ds))
        self.r_ema_decay = float(getattr(cfg, "r_ema_decay", 0.99))
        self._saved = {}
        # P0.78：跨 chunk 累积均值的偏移量（prev_cumsum, prev_count）；None = 从序列起点开始
        self._cum_in = None
        self._cum_out = None

    # ---- write ----
    def _causal_mean(self, H):
        """P0.78 L1：h_t = mean(H[0..t])，逐 token 因果均值，支持跨 chunk 偏移。

        偏移是必须的：chunk 2 的 t=0 位置应等于 mean(H[0..chunk1_end])，
        否则会做出「单 chunk 过、多 chunk 漏」的假修复（DANGER_LIST #9）。
        """
        B, T, _ = H.shape
        cs = torch.cumsum(H, dim=1)                                   # [B,T,d]
        cnt = torch.arange(1, T + 1, device=H.device, dtype=H.dtype).view(1, T, 1)
        prev = getattr(self, "_cum_in", None)
        if prev is not None:
            pcs, pcnt = prev
            cs = cs + pcs.to(cs.dtype).reshape(pcs.shape[0], 1, -1)
            cnt = cnt + float(pcnt)
        self._cum_out = (cs[:, -1].contiguous(), float(cnt[0, -1, 0]))
        return cs / cnt

    def write_causal(self, H):
        """P0.78 L1：因果版写入——逐 token 状态 S_t，token 注意力只在 s<=t 上做 softmax。

        与 write() 的区别：write() 在整段 T 个 token 上做 softmax（chunk 级聚合，必然泄漏未来）；
        这里对每个输出位置 t 只在 [0..t] 上归一化，因此 S_t 只依赖 H[0..t]。
        不动 write()，P0.24/P0.26 那批走 affine 路径的结论不受影响。
        """
        if self.selective_write or self.attn_temp > 0 or self.wv_t_slot is not None:
            raise NotImplementedError(
                "P0.78 write_causal 只实现主路径（selective_write/attn_temp/wv_t_slot 均为默认关）")
        B, T, _ = H.shape
        n = int(self.q_slot.shape[0])
        Qt = self.wq_t(H)                                             # [B,T,ds]
        Kt = self.wk_t(H)                                             # [B,T,ds]
        bias = self.w_bias(H)                                         # [B,T,ds] 逐 token（因果）
        Q = self.q_slot.view(1, 1, -1, Qt.shape[-1]) + bias.unsqueeze(2)   # [B,T,n,ds]
        # P2.03: einsum("btnd,bsd->btns") measured 9.0 MB fwd / 18.7 MB bwd vs
        # bmm at 0.5 / 2.6 MB for the SAME math -- a 7x difference on a 1.1 MB
        # tensor. bmm does not materialise the [B,T,n,T,ds] product tensor.
        q_flat = Q.reshape(B, T * n, -1)                              # [B,T*n,ds]
        logit = torch.bmm(q_flat, Kt.transpose(1, 2)) * self.scale    # [B,T*n,T]
        logit = logit.view(B, T, n, T)                                # [B,T,n,T]
        idx = torch.arange(T, device=H.device)
        # 输出位置 t（dim0）只允许看 key 位置 s <= t（dim1）。写成 s>=t 就是反因果（保留未来）。
        mask = (idx[None, :] <= idx[:, None])                         # [t_out, s_key]
        logit = logit.masked_fill(~mask.view(1, T, 1, T), float("-inf"))
        att = torch.softmax(logit, dim=-1)                            # [B,T,n,T]
        V = self.wv_t(H) if self.wv_t is not None else H              # 值
        S = torch.einsum("btns,bsd->btnd", att, V)                    # [B,T,n,ds]
        self._saved["causal_write_used"] = True
        self._saved["write_causal_used"] = True
        return S

    def write(self, H):
        Qt = self.wq_t(H)
        Kt = self.wk_t(H)
        bias = self.w_bias(H.mean(dim=1))
        Q = self.q_slot.unsqueeze(0) + bias.unsqueeze(1)
        if self.attn_temp > 0:
            # 方案C: cosine attention.  With 1/sqrt(d_state) the token logits have std ~0.005
            # (measured), so both softmaxes sit at the uniform fixed point and tok collapses to
            # one vector -> S0_n == mean(tok) -> rank(S0) == 1 for any projection width.
            t = self.attn_temp
            Qn_t = nn.functional.normalize(Qt.float(), dim=-1).to(Qt.dtype)
            Kn_t = nn.functional.normalize(Kt.float(), dim=-1).to(Kt.dtype)
            logit_tok = torch.einsum("btd,bsd->bts", Qn_t, Kn_t) / t
        else:
            logit_tok = torch.einsum("btd,bsd->bts", Qt, Kt) * self.scale
        att = torch.softmax(logit_tok, dim=-1)
        # P0.16A：写门控（v_t < 0.5 的 token 不参与写；至少保留 1 个 token 防 NaN）
        if self.selective_write:
            v = torch.sigmoid(self.w_v(H))                  # [B, T, 1]
            gate = (v >= 0.5).to(att.dtype)                 # [B, T, 1]
            if bool((gate.sum(dim=1, keepdim=True) == 0).any()):
                idx = v.squeeze(-1).argmax(dim=1, keepdim=True)   # [B, 1]
                gate = gate.scatter(1, idx.unsqueeze(-1), 1.0)
            att = att * gate
            att = att / att.sum(dim=1, keepdim=True).clamp_min(1e-9)
            self._saved["write_gate_frac"] = gate.mean()

        if self.wv_t_slot is not None:
            # 方案D: slot-specific write values.  Vn[t, n] = H_t W_n, so even with a uniform
            # attention each slot averages inside its OWN projection space and the slots can
            # no longer be identical by construction.
            #
            Vn = torch.einsum("btd,nde->bnte", H, self.wv_t_slot)      # [B, slots, T, ds]
            tok = torch.einsum("bts,bnse->bnte", att, Vn)              # [B, slots, T, ds]
            if self.attn_temp_slot > 0:
                tokn = nn.functional.normalize(tok.float(), dim=-1).to(tok.dtype)
                Qn_s = nn.functional.normalize(Q.float(), dim=-1).to(Q.dtype)
                logit_slot = torch.einsum("bne,bnte->bnt", Qn_s, tokn) / self.attn_temp_slot
            else:
                logit_slot = torch.einsum("bne,bnte->bnt", Q, tok) * self.scale
            A = torch.softmax(logit_slot, dim=-1)
            S0 = torch.einsum("bnt,bnte->bne", A, tok)
            tok_diag = tok[0].mean(0)
        else:
            Vt = self.wv_t(H)
            tok = torch.einsum("bts,bsd->btd", att, Vt)
            if self.attn_temp_slot > 0:
                tokn = nn.functional.normalize(tok.float(), dim=-1).to(tok.dtype)
                Qn_s = nn.functional.normalize(Q.float(), dim=-1).to(Q.dtype)
                logit_slot = torch.einsum("bnd,btd->bnt", Qn_s, tokn) / self.attn_temp_slot
            else:
                logit_slot = torch.einsum("bnd,btd->bnt", Q, tok) * self.scale
            A = torch.softmax(logit_slot, dim=-1)
            S0 = torch.einsum("bnt,btd->bnd", A, tok)
            tok_diag = tok[0]
        # P5d3c10 diagnostics: are the two softmaxes numerically uniform (-> rank(S0) == 1)?
        if self.diag:
            with torch.no_grad():
                p = A.detach().clamp_min(1e-12)
                pa = att.detach().clamp_min(1e-12)
                self._saved["A_write"] = A.detach()
                self._saved["A_write_ent"] = float((-(p * p.log()).sum(-1)).mean())
                self._saved["A_write_max"] = float(A.detach().max(dim=-1).values.mean())
                self._saved["logit_slot_std"] = float(logit_slot.detach().std())
                self._saved["att_tok_ent"] = float((-(pa * pa.log()).sum(-1)).mean())
                self._saved["att_tok_max"] = float(att.detach().max(dim=-1).values.mean())
                self._saved["logit_tok_std"] = float(logit_tok.detach().std())
                self._saved["q_bias_ratio"] = float(self.q_slot.detach().norm()
                                                   / (bias.detach().norm() + 1e-12))
                self._saved["tok"] = tok_diag.detach()
        self._saved["S0"] = self._apply_precision(S0)
        return self._saved["S0"]

    def _apply_precision(self, S):
        """P0.16A：锚点槽 / 工作槽分别按 cfg 精度做 fake quant。"""
        a = min(self.anchor_slots, S.shape[1])
        parts = []
        if a > 0:
            parts.append(slot_quant(S[:, :a], self.anchor_precision))
        if a < S.shape[1]:
            parts.append(slot_quant(S[:, a:], self.work_precision))
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    # ---- update ----
    @staticmethod
    def _rotate(x, theta):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        c, s = torch.cos(theta), torch.sin(theta)
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        out = torch.stack([y1, y2], dim=-1).flatten(-2)
        return out

    def _update_once(self, S):
        """单步状态更新（recur / converge 共用）。"""
        Q = torch.einsum("bnd,nde->bne", S, self.wq_slot)
        Kk = torch.einsum("bnd,nde->bne", S, self.wk_slot)
        V = torch.einsum("bnd,nde->bne", S, self.wv_slot)
        logits = torch.einsum("bnd,bmd->bnm", Q, Kk) * self.scale
        E = torch.softmax(logits, dim=-1)                    # full bandwidth, no pruning
        U = torch.einsum("bnm,bmd->bnd", E, V)
        if self.u_center:
            # 方案E: keep only the slot-to-slot deviation; the common component is what
            # makes the states of different samples converge over the K steps.
            U = U - U.mean(dim=1, keepdim=True)
            if self.u_norm:
                # 方案E2: inject the deviation at the state's own magnitude
                U = U * (S.norm(dim=-1, keepdim=True) / (U.norm(dim=-1, keepdim=True) + 1e-6))
        if self.diag:
            with torch.no_grad():
                pe = E.detach().clamp_min(1e-12)
                self._saved["E_ent"] = float((-(pe * pe.log()).sum(-1)).mean())
                self._saved["E_logit_std"] = float(logits.detach().std())
                self._saved["E_max"] = float(E.detach().max(dim=-1).values.mean())
                Un = U.detach()[0]
                Un = Un / (Un.norm(dim=-1, keepdim=True) + 1e-12)
                Cu = Un @ Un.T
                m = Cu.shape[0]
                self._saved["U_slot_cos"] = float(
                    (Cu.sum() - m) / (m * (m - 1)) if m > 1 else 0.0)
        g = torch.sigmoid(self.wg(torch.cat([S, U], dim=-1)))
        theta = self.rot(torch.cat([S, U], dim=-1))
        S_new = self.norm(S + self._rotate(g * U, theta) + self.e_id)
        S_new = S_new * (1.0 + torch.tanh(self.e_id))        # multiplicative identity
        # P0.16A：锚点槽在 K 步递推中冻结（不参与覆盖）
        a = min(self.anchor_slots, S.shape[1])
        if a > 0:
            S_new = torch.cat([S[:, :a], S_new[:, a:]], dim=1)
        # P0.16A：覆盖判据（工作槽只有 ||new|| > ||old|| 才替换；norm 规则）
        if self.overwrite_rule == "norm" and a < S.shape[1]:
            old_n = S[:, a:].norm(dim=-1, keepdim=True)
            new_n = S_new[:, a:].norm(dim=-1, keepdim=True)
            keep = (new_n <= old_n).to(S.dtype)
            S_new = torch.cat([S_new[:, :a],
                               keep * S[:, a:] + (1.0 - keep) * S_new[:, a:]], dim=1)
            self._saved["ow_accept"] = keep.mean()
        return self._apply_precision(S_new)

    def recur(self, S0, collect=True):
        S = S0
        # P1.96: these are kept ON THE GRAPH on purpose. They used to be detached
        # here (and again in forward()), because "the regularisation terms only read
        # values". That was the assumption, not a measurement: L_write is a hinge on
        # cos(S_i, S_j), so its WHOLE POINT is to push those states apart, and with a
        # detached input its gradient is exactly 0. Measured before the fix:
        # L_write.requires_grad == False while L_ent / L_div were True, so
        # lambda_write=0.5 did nothing to training. What actually must not stay live
        # is the diagnostic copy (`_saved["states"]`), and forward() still detaches
        # THAT -- see the states / states_live split there.
        # P2.10: the cost is controlled where it belongs, by checkpointing each step
        # of the recurrence (below), not by severing the graph and calling the
        # resulting zero gradient an optimisation.
        states = [S0 if torch.is_tensor(S0) else S0]
        # P2.10: the real cost is the RECURRENCE's autograd chain -- measured
        # 307 MB of live graph per sea cell for what is only 5.2 MB of actual
        # tensors, because backward materialises a gradient per intermediate of
        # every one of the K steps. Recompute each step instead of storing it.
        # This is checkpointing the recurrence ONLY, not the layer: P1.93 showed
        # whole-layer checkpointing costs more because it duplicates the
        # persistent-state buffers.
        _ckpt = bool(getattr(self, "ckpt_recur", True)) and self.training
        for _ in range(self.K):
            if _ckpt:
                S = ckpt.checkpoint(self._update_once, S, use_reentrant=False)
            else:
                S = self._update_once(S)
            states.append(S)
        # the live tensor for the readout path is `S` itself, not `states[-1]`
        if collect and self.diag:
            with torch.no_grad():
                cs = []
                for St in states:
                    v = St[0].float() if St.dim() > 2 else St.float()
                    vn = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
                    C = vn @ vn.T
                    mm = C.shape[0]
                    cs.append(round(float((C.sum() - mm) / (mm * (mm - 1))), 4) if mm > 1 else 0.0)
                self._saved["state_slot_cos"] = cs
        return S, states

    def _converge(self, S0):
        """P0.18 on 语义：阻尼 Picard 迭代到不动点。

        S_{k+1} = S_k + damp * (F(S_k) - S_k)，F = _update_once。
        不动点满足 F(S*) = S*，与 damp 无关；damp<1 用于把迭代压成收缩候选。
        """
        S = S0
        states = [S0]
        resid = None
        resid_traj = []
        norm_traj = [float(S0.norm().detach())]
        tol = float(getattr(self, "state_tol", 1e-4))
        maxit = int(getattr(self, "max_state_iters", 32))
        damp = float(getattr(self, "state_damping", 0.2))
        it = 0
        for it in range(1, maxit + 1):
            F = self._update_once(S)
            S_new = S + damp * (F - S)
            resid = float(((S_new - S).norm() / (S.norm() + 1e-8)).detach())
            resid_traj.append(resid)
            S = S_new
            states.append(S)
            norm_traj.append(float(S.norm().detach()))
            if resid < tol:
                break
        self._saved["conv_traj"] = resid_traj
        self._saved["conv_norms"] = norm_traj
        return S, states, it, resid

    # ---- P0.20：a 参数化访问器 ----
    def a_vec_param(self):
        return self.a_logit if self.a_param == "logit" else self.log_lambda

    def a_of(self, p=None):
        """a = sigmoid(a_logit) 或 a = exp(-softplus(log_lambda))。"""
        p = self.a_vec_param() if p is None else p
        if self.a_param == "logit":
            return torch.sigmoid(p)
        return torch.exp(-torch.nn.functional.softplus(p))

    # ---- readout ----
    def readout(self, H, S):
        Qr = self.wq_r(H)
        if S.dim() == 5:      # P0.26 矩阵海 [B,T,n,ds,ds]：r = M @ q，再用 q 打分做槽加权
            if self.readout_mode == "orth":
                # P0.39：相关读出——用该位置的固定 Hadamard 码做投影，不求逆
                dsx = self.wo_r.in_features
                codes = self.H_code[:S.shape[1]].to(S.dtype)          # [T,ds]
                if codes.shape[0] < S.shape[1]:
                    raise RuntimeError("P0.39 orth 读出：位置码不足（T=%d > d_state=%d）"
                                       % (S.shape[1], dsx))
                ret = torch.einsum("btnsu,tu->btns", S, codes) / float(dsx)
                self._saved["readout_reverse_used"] = False
            else:
                if self.readout_reverse:
                    # P0.27: r = Mᵀ q. Only meaningful for the matrix sea: the state is
                    # [n,ds,ds], so Mᵀ is a genuinely different linear map from M (the
                    # write is a sum of outer products v⊗k, i.e. rank-1 *factorised*, and
                    # transposing swaps the roles of key and value). Without this the flag
                    # was read into self.readout_reverse and never used again -- measured
                    # max|dlogit| = 0.0 between the two settings on identical weights.
                    ret = torch.einsum("btnsu,btu->btns", S.transpose(-1, -2), Qr)
                else:
                    ret = torch.einsum("btnsu,btu->btns", S, Qr)         # 每槽取回一个 ds 向量
                self._saved["readout_reverse_used"] = self.readout_reverse
            logits_r = (ret * Qr.unsqueeze(2)).sum(-1) * self.scale
            A_r = torch.softmax(logits_r, dim=-1)
            Rm = torch.einsum("btn,btns->bts", A_r, self.wv_r(ret))
            S_diag = S[:, -1]
        elif S.dim() == 4:      # P0.21：逐 token 因果状态 [B,T,n,ds]
            logits_r = torch.einsum("btd,btnd->btn", Qr, S) * self.scale
            A_r = torch.softmax(logits_r, dim=-1)
            Rm = torch.einsum("btn,btnd->btd", A_r, self.wv_r(S))
            S_diag = S[:, -1]
            self._saved["readout_reverse_used"] = False   # no [ds,ds] matrix to transpose
        else:
            logits_r = torch.einsum("btd,bnd->btn", Qr, S) * self.scale
            A_r = torch.softmax(logits_r, dim=-1)
            Rm = torch.einsum("btn,bnd->btd", A_r, self.wv_r(S))
            S_diag = S
            self._saved["readout_reverse_used"] = False   # no [ds,ds] matrix to transpose
        # S6: the EMA used to be updated HERE, inside the forward. With grad_checkpoint the
        # backward recomputes the forward, so it was updated twice per step and the gradient
        # saw a different centring term than the forward used. It also made "same input
        # twice" non-reproducible, which is this project's main diagnostic. The update is
        # now explicit: callers that train must call update_readout_ema() once per step.
        if self.training:
            self._last_Rm_mean = Rm.detach().mean(dim=(0, 1))
        
        Rm = Rm - self.r_mean_ema.to(Rm.dtype)
        R = self.rmsnorm_R(self.wo_r(Rm)) * self.s_R
        self._saved["A_r"] = A_r
        self._saved["A_r_logits"] = logits_r      # C1 supervision needs the pre-softmax scores
        self._saved["R"] = R                      # C2 supervision needs the readout output
        self._saved["R_mid"] = Rm
        self._saved["S"] = S_diag
        # per-sample readout state for the P5d3c5 auxiliary head (kept on the graph)
        self._saved["R_state"] = Rm.mean(dim=1)                     # [B, ds]
        if self.diag:
            with torch.no_grad():
                g = float(torch.sigmoid(self.alpha_r))
                rn = float(R.detach().norm())
                hn = float(H.detach().norm()) + 1e-12
                self._saved["gate"] = g
                self._saved["alpha_r"] = float(self.alpha_r.detach())
                self._saved["R_over_H_raw"] = rn / hn
                self._saved["R_over_H_gated"] = g * rn / hn
        return R

    def update_readout_ema(self):
        """fold the most recent readout into the running mean. Call once per step."""
        v = getattr(self, "_last_Rm_mean", None)
        if v is None:
            return
        with torch.no_grad():
            d = float(getattr(self, "r_ema_decay", 0.99))
            self.r_mean_ema.mul_(d).add_((1.0 - d) * v)

    def forward(self, H):
        if self.training and self.h_noise_std > 0:
            H = H + torch.randn_like(H) * float(self.h_noise_std)
        # The persisted state used to be assigned only inside `if affine:` and
        # `elif self.causal_write:`. Those are the ONLY two branches that set it, so:
        #   persist=T affine=F causal=F -> UnboundLocalError: S_persist (measured)
        #   persist=T affine=F causal=T -> the causal branch returns early, so
        #                                  _persist_out kept its __init__ value None and
        #                                  EVERY chunk reported a None state (measured:
        #                                  state_out = [None, None] for two sea cells)
        # Both are silent-or-crash failures of a flag the caller asked for. Declare it
        # up front and refuse loudly if a branch still failed to produce one.
        S_persist = None
        S0 = None
        # Drop any live list left by a previous step. With grad_checkpoint the backward
        # re-runs this forward, so the pop inside sea_losses() (which happens before
        # backward) can be post-dated by a recompute; clearing here keeps the live list
        # scoped to one forward instead of pinning a stale state between steps.
        self._saved.pop("states_live", None)
        cin = getattr(self, "_carry_in", None)
        pin = getattr(self, "_persist_in", None) if self.persist_state else None
        affine = bool(self.persist_state and getattr(self, "affine_state", False))
        if affine:
            # P0.18-Gate-B：仿射不动点算子
            #   F(S) = a ⊙ S + b，b = (1-a) ⊙ (a⊙S_prev + W_w·h + α·route)
            #   不动点 S* = a⊙S_prev + W_w·h + α·route；Lipschitz = max(a) < 1
            # P0.21：causal_write=True 时 h 改为逐 token 因果均值 h_t=mean(H[0..t])，
            #        S 变 [B,T,n,ds]，读出按位置取 S_t；默认 False（旧行为不变）。
            n_slot = int(self.a_of().numel())
            if getattr(self, "_p019_tie_lambda", False):
                a = self.a_of(self.a_vec_param().mean()).reshape(1, 1)
            else:
                a = self.a_of().unsqueeze(-1)
            grow = bool(getattr(self, "_p019_grow", False))
            uniform = getattr(self, "_p019_rule", "learned") == "uniform"
            S_prev = pin
            if grow and S_prev is not None and S_prev.shape[1] > n_slot:
                S_prev = S_prev[:, -n_slot:, :]
            if self.causal_write:
                hseq = self._causal_mean(H)                          # [B,T,d] 已见 token 均值（含跨 chunk 偏移）
                self._saved["hseq"] = hseq
                if self.matrix_sea:
                    # P0.27：写入内容的三种取法（默认 mean = P0.26 行为）
                    wm = getattr(self, "write_mode", "mean")
                    if wm == "inst":
                        hseq = H                                     # 瞬时 H_t
                    elif wm == "diff":
                        hm = torch.cat([torch.zeros_like(H[:, :1]), H[:, :-1]], dim=1)
                        hseq = H - hm                                # 差分 H_t - H_{t-1}（h_{-1}=0）
                    self._saved["write_mode_used"] = wm
                if self.matrix_sea:
                    # P0.26：M_t = a·M_{t-1} + (R_i ⊙ v_t) ⊗ k_t ；闭式展开为因果加权和
                    #   M_t = a^{t+1}·S_prev + Σ_{s≤t} a^{t-s}·V_s
                    v = self.W_w(hseq)                               # [B,T,ds] 内容（orth 下即 W_v）
                    B_, T_, dsx = v.shape
                    role = self.R.to(v.dtype).view(1, 1, n_slot, -1)      # ±1 按槽 [1,1,n,ds]
                    vi = v.unsqueeze(2) * role                       # [B,T,n,ds] 槽 i 的内容
                    if self.readout_mode == "orth":
                        # P0.39：键 = 固定 Hadamard 行（按位置分配），与内容脱钩；读出做相关、不求逆
                        if pin is not None:
                            raise RuntimeError(
                                "P0.39 orth 读出要求单 chunk（T ≤ d_state=%d）：当前序列已跨 chunk，"
                                "位置码会别名 / 超出 Hadamard 行数。按边界规则报错停下（不静默截断）。" % dsx)
                        if T_ > dsx:
                            raise RuntimeError(
                                "P0.39 orth 读出：T=%d > d_state=%d，Hadamard 码不够。"
                                "按边界规则报错停下（不静默截断/降级）。" % (T_, dsx))
                        codes = self.H_code[:T_].to(v.dtype)         # [T,ds] ±1 正交
                        # P2.12: Vout is [B,T,n,ds*ds] = 151 MB at the 514M config
                        # and is kept on the graph only to feed the next einsum.
                        # Recompute it in backward instead of storing it.
                        def _build_vout(vi_=vi, codes_=codes, B2=B_, T2=T_, n2=n_slot):
                            return (vi_.unsqueeze(-1) * codes_.view(1, T2, 1, 1, -1)
                                    ).reshape(B2, T2, n2, -1)
                        if ckpt is not None and self.training:
                            Vout = ckpt.checkpoint(_build_vout, use_reentrant=False)
                        else:
                            Vout = _build_vout()
                    else:
                        k = self.W_k(hseq)                           # [B,T,ds] 键（来自内容）
                        def _build_vout2(vi_=vi, k_=k, B2=B_, T2=T_, n2=n_slot):
                            return (vi_.unsqueeze(-1) * k_.unsqueeze(2).unsqueeze(-2)
                                    ).reshape(B2, T2, n2, -1)
                        if ckpt is not None and self.training:
                            Vout = ckpt.checkpoint(_build_vout2, use_reentrant=False)
                        else:
                            Vout = _build_vout2()
                    av = a.reshape(-1)                               # [n]
                    idx = torch.arange(T_, device=H.device, dtype=H.dtype)
                    # P0.69 FIX：Wd 按 [s,t] 建（行=读出位置 s，列=写入位置 t）：
                    #   dts[s,t] = s-t，caus[s,t] = (s>=t)  →  Wd[s,t] = a^(s-t) for t<=s
                    # 旧代码 einsum 写成 "tsn,..."，把首维当 t 读 → 等价 Mt[s]=Σ_{t>=s} a^(t-s) Vout[t]
                    # （未来加权，t=s 权重恒 1）→ Mt[s]≈Vout[s]，状态里没有历史 token，记忆容量 0。
                    # 现改为 "stn,..."，与 Wd 的 [s,t] 约定一致：Mt[s]=Σ_{t<=s} a^(s-t) Vout[t]。
                    dts = (idx[:, None] - idx[None, :]).clamp(min=0)  # [T,T] dts[s,t]=s-t
                    caus = (idx[:, None] >= idx[None, :]).to(H.dtype)  # caus[s,t]=(s>=t)
                    Wd = (av.view(1, 1, n_slot) ** dts.unsqueeze(-1)) * caus.unsqueeze(-1)
                    Mt = torch.einsum("stn,btne->bsne", Wd, Vout)     # [B,T,n,ds*ds]
                    Mt = Mt.reshape(B_, T_, n_slot, self.W_w.out_features,
                                    self.W_w.out_features)
                    if S_prev is not None:
                        decay = av.view(1, 1, n_slot) ** (idx.view(1, T_, 1) + 1.0)
                        Mt = Mt + decay.unsqueeze(-1).unsqueeze(-1) * S_prev[:, None]
                    S_tok = Mt
                    S_last = S_tok[:, -1]
                    S = S_tok
                    S_persist = S_last
                    states = [S_last]
                    self._saved["causal_write_used"] = True
                    self._saved["matrix_used"] = True
                else:
                    u = self.W_w(hseq)                                   # [B,T,ds]
                    r = torch.softmax(self.route_w(hseq), dim=-1)        # [B,T,n]
                    ue = u.unsqueeze(2)                                  # [B,T,1,ds]
                    if self.role_binding:
                        # P0.24：内容 ⊙ 角色表。R 是 [n_slot, ds] 的 Rademacher(±1) 固定标签，
                        # 槽 i 写入 R[i] ⊙ u 而不是同一个 u —— 把 rank(S) 从 span{u,1} 张开。
                        ue = self.R.to(ue.dtype).view(1, 1, n_slot, -1) * ue
                    w = ue + self.alpha * r.unsqueeze(-1)                # [B,T,n,ds]
                    if uniform:
                        a = torch.full_like(a, 0.5)
                        w = w.mean(dim=2, keepdim=True).expand(-1, -1, n_slot, -1)
                    base = S_prev[:, None] if S_prev is not None else 0.0
                    S_tok = a.reshape(1, 1, -1, 1) * base + w           # [B,T,n,ds]
                    S_last = S_tok[:, -1]
                    if grow:
                        S = S_last if pin is None else torch.cat([pin, S_last], dim=1)
                        self._saved["grow_slots"] = int(S.shape[1])
                        S_persist = S
                    else:
                        S = S_tok
                        S_persist = S_last
                    states = [S_last]
                    self._saved["causal_write_used"] = True
            else:
                hbar = H.mean(dim=1)                                 # [B, d]
                u = self.W_w(hbar).unsqueeze(1)                      # [B,1,ds]
                r = torch.softmax(self.route_w(hbar), dim=-1)        # [B, n]
                S_write = u + self.alpha * r.unsqueeze(-1)           # [B,n,ds]
                if uniform:
                    a = torch.full_like(a, 0.5)
                    S_write = S_write.mean(dim=1, keepdim=True).expand(-1, n_slot, -1)
                S_prev = S_prev if S_prev is not None else torch.zeros_like(S_write)
                spawn = a * S_prev + S_write                         # 闭式不动点
                if grow:
                    S = spawn if pin is None else torch.cat([pin, spawn], dim=1)
                    states = [S]
                    self._saved["grow_slots"] = int(S.shape[1])
                elif self.state_mode == "closed_form":
                    S, states = spawn, [spawn]
                    self._saved["closed_form_used"] = True
                else:
                    b = (1.0 - a) * spawn
                    init = getattr(self, "_conv_init", None)
                    S = init if init is not None else (pin if pin is not None
                                                       else torch.zeros_like(spawn))
                    states = [S]
                    resid_traj, norm_traj = [], [float(S.norm().detach())]
                    tol = float(getattr(self, "state_tol", 1e-4))
                    maxit = int(getattr(self, "max_state_iters", 32))
                    it = 0
                    resid = None
                    for it in range(1, maxit + 1):
                        S_new = a * S + b
                        resid = float(((S_new - S).norm() / (S.norm() + 1e-8)).detach())
                        resid_traj.append(resid)
                        S = S_new
                        states.append(S)
                        norm_traj.append(float(S.norm().detach()))
                        if resid < tol:
                            break
                    self._saved["conv_traj"] = resid_traj
                    self._saved["conv_norms"] = norm_traj
                    self._saved["conv_iters"] = it
                    self._saved["conv_resid"] = resid
                S_persist = S
        elif self.causal_write:
            # P0.78 L1+L2：非 affine 路径也走因果写入（原来 causal_write 只在 if affine: 里生效）
            # 逐 token 状态 S_t，S_t 只依赖 hseq[0..t] = mean(H[0..t]) → 无未来信息、无答案泄漏。
            hseq = self._causal_mean(H)
            S = self.write_causal(hseq)                  # [B,T,n,ds]
            # This branch used to `return` here, before the `if self.persist_state:`
            # below, so persist_state=True + causal_write=True + affine_state=False
            # left _persist_out at its __init__ value None: measured state_out ==
            # [None, None] for two sea cells on EVERY chunk, i.e. the flag did
            # nothing at all. Two things were missing, both fixed here:
            #
            #   (a) the chunk's state was never captured;
            #   (b) `pin` (the state_in of the previous chunk) was not consumed by
            #       this path AT ALL, so even a correct capture would have made
            #       chunk 2 identical to chunk 2 fed None (measured: max|dlogit| =
            #       0.0 for state_in=st vs state_in=None).
            #
            # (b) now mirrors what the matrix-sea branch already does at
            #     `Mt = Mt + decay * S_prev`: the previous chunk's state decays into
            #     this chunk's per-token state as a^(t+1). With pin=None the states
            #     are exactly S_tok[t], i.e. byte-identical to the old behaviour, so
            #     single-chunk runs (state_in=None) cannot change.
            if pin is not None:
                av = self.a_of().reshape(1, 1, -1)                     # [1,1,n]
                idx = torch.arange(S.shape[1], device=S.device, dtype=S.dtype)
                decay = av ** (idx.view(1, -1, 1) + 1.0)               # [1,T,n]
                S = S + decay.unsqueeze(-1) * pin[:, None]
            states = [S[:, -1]]
            S_persist = S[:, -1]
            # P1.91: hseq is [B,T,n,ds] and was pinned on the graph; detach it
            # (only used for diagnostics / causal-write reuse, never for grads).
            self._saved["hseq"] = hseq.detach()
            self._saved["causal_write_used"] = True
        else:
            if pin is not None:
                # 解析极限：闭式衰减 + 本次写入（一次求值，不重算历史）
                S0 = self.a_of().unsqueeze(-1) * pin + self.write(H)
            elif getattr(self, "state_direct", False) and cin is not None:
                mode = getattr(self, "state_direct_mode", "full")
                if mode == "lowrank":
                    S0 = self.oc_proj_up(self.oc_proj_down(cin))
                elif mode == "slots_only":
                    # [B, slots, ds] x [slots', slots] -> 只混 slots 轴
                    S0 = torch.einsum("bmd,nm->bnd", cin, self.oc_proj_slots)
                elif mode == "identity":
                    S0 = cin
                else:
                    S0 = self.oc_proj(cin)
            else:
                S0 = self.write(H)
            if self.state_mode == "closed_form":
                raise NotImplementedError(
                    "P0.18: closed-form S* not derived; use state_mode='converge' (on) — "
                    "skip-recur 不是解析极限")
            if self.state_mode == "converge":
                S, states, it, resid = self._converge(S0)
                self._saved["conv_iters"] = it
                self._saved["conv_resid"] = resid
            else:
                S, states = self.recur(S0)
            # persist_state with neither affine nor causal_write: the stored state is
            # the final state of this chunk. Until now this branch set nothing and
            # persist=True/affine=False/causal=False died with UnboundLocalError on
            # `S_persist`; persist=True/causal=True returned early with None instead
            # (both measured on the pre-fix code).
            S_persist = S
        if self.persist_state:
            # Loud, not silent: persist_state=True asks for a state to be handed to the
            # next chunk. If the branch taken produced none, every later chunk silently
            # restarts from zero and the whole cross-chunk protocol measures nothing.
            if S_persist is None:
                raise RuntimeError(
                    "persist_state=True but no state was produced (affine_state=%s, "
                    "causal_write=%s, matrix_sea=%s). Refusing to return None state "
                    "silently; run v2_loop_4_pathway.py to reproduce."
                    % (self.affine_state, self.causal_write, self.matrix_sea))
            self._persist_out = S_persist
        # P1.90/P1.91: the sea branches must NOT pin the autograd graph.
        # `states` is a list of per-step tensors [B,T,n,ds]; when stored live it
        # keeps every intermediate of the recurrent write on the graph, which is
        # what made grad_checkpointing save nothing (P1.90: -17%).
        #
        # BUT the two uses are not the same use. Diagnostics want VALUES (detached is
        # correct, and it is what keeps grad_checkpointing from being pointless). The
        # L_write regulariser wants GRADIENTS. sea_losses() was reading this detached
        # list, so L_write.requires_grad was False (measured) while L_ent / L_div were
        # True -- lambda_write=0.5 had EXACTLY zero effect on training. Keep both: the
        # detached list for diagnostics (unchanged), and a second, live list consumed
        # only by sea_losses(), released once the loss has been taken.
        self._saved["states"] = [s.detach() for s in states]
        self._saved["states_live"] = list(states)
        try:
            self._saved["S_out"] = self._saved["states"][-1]
        except (IndexError, TypeError):
            self._saved["S_out"] = S0.detach() if torch.is_tensor(S0) else S0
        R = self.readout(H, S.detach() if (self.detach_state and self.training) else S)
        gate = torch.sigmoid(self.alpha_r)
        return H + gate.to(H.dtype) * R.to(H.dtype)


class SODLayer(nn.Module):
    def __init__(self, cfg: SODConfig, with_sea: bool):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.att = SelfAttention(cfg.d_model, cfg.n_heads,
                                 rope_theta=getattr(cfg, "rope_theta", 0.0))
        self.n2 = RMSNorm(cfg.d_model)
        # V3.0 组件①：no_ffn=True 时去掉 FFN，由海流块承担逐 token 变换
        self.no_ffn = bool(getattr(cfg, "no_ffn", False))
        self.ffn = None if self.no_ffn else FFN(cfg.d_model, cfg.ffn_mult)
        self.sea = SeaCell(cfg) if with_sea else None

    def forward(self, x):
        x = x + self.att(self.n1(x))
        if self.ffn is not None:
            x = x + self.ffn(self.n2(x))
        if self.sea is not None:
            x = self.sea(x)
        return x


class SODModel(nn.Module):
    def __init__(self, cfg: SODConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)   # P3b fix: was N(0,1) -> huge logits
        # P0 对照：cfg.no_sea=True 时完全不插 SeaCell（纯 Transformer 基线）
        _no_sea = bool(getattr(cfg, "no_sea", False))
        # V3.0 组件①：sea_all=True 时每层都插海流块（配合 no_ffn 用海流替代 FFN）
        _sea_all = bool(getattr(cfg, "sea_all", False))
        self.layers = nn.ModuleList([
            SODLayer(cfg, with_sea=(not _no_sea and
                                    (_sea_all or i % cfg.sea_every_n == cfg.sea_every_n - 1)))
            for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight                  # tied
        self.sea_cells = [l.sea for l in self.layers if l.sea is not None]

    def forward(self, ids, labels=None, state_in=None, return_state=False):
        _persist = bool(getattr(self.cfg, "persist_state", False))
        if _persist:
            sts = state_in if state_in is not None else [None] * len(self.sea_cells)
            # zip() silently stops at the shorter sequence: a state_in with fewer
            # entries than there are sea cells set only the first few and left the rest
            # holding whatever `_persist_in` was left at by the PREVIOUS call -- a stale
            # state from a different chunk, with no error. A missing entry is a caller
            # bug (the list is produced one-per-cell by this very method), so refuse it
            # instead of quietly reusing an old one.
            assert len(sts) == len(self.sea_cells), (
                "state_in has %d entries but the model has %d sea cells; pass one state "
                "per cell (or None to start fresh)" % (len(sts), len(self.sea_cells)))
            for c, st in zip(self.sea_cells, sts):
                c._persist_in = st
        x = self.emb(ids)
        # V3.0 组件②：state_direct 时把上一个海流块的终态传给下一个（跳过 H）
        _direct = bool(getattr(self.cfg, "state_direct", False))
        carry = None
        for l in self.layers:
            if _direct and l.sea is not None:
                l.sea._carry_in = carry
            if self.cfg.grad_checkpoint and self.training:
                x = ckpt.checkpoint(l, x, use_reentrant=False)
            else:
                x = l(x)
            if _direct and l.sea is not None:
                carry = l.sea._saved.get("S_out", None)
        h = self.norm(x)
        logits = self.lm_head(h)
        state_out = ([c._persist_out for c in self.sea_cells] if _persist else None)
        if labels is None:
            return (logits, state_out) if return_state else logits
        loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1), ignore_index=-100)
        return loss, logits

    def sea_losses(self, thr=0.3):
        """all-level L_write + attention entropy + slot divergence over the sea cells.

        P0 对照（no_sea）时没有海流块，返回与 CE 同 device 的零 tensor，
        避免下游 .detach() 拿到 float 而报错。
        """
        if not self.sea_cells:
            z = torch.zeros((), device=self.emb.weight.device, requires_grad=True)
            return z, z, z
        lw = 0.0
        ent = 0.0
        div = 0.0
        n = 0
        n_states = 0        # how many per-step states actually fed lw
        for c in self.sea_cells:
            # L_write needs GRADIENTS, so it reads the live list (``states_live``),
            # not the detached one that diagnostics use. Before this, L_write was
            # built out of `states` = [s.detach() ...] and therefore had
            # requires_grad == False: measured lw.requires_grad False while both
            # ent and div were True, so lambda_write=0.5 contributed exactly 0.
            st = c._saved.get("states_live")
            if st is None:
                st = c._saved.get("states")
            if st is None:
                continue
            for S in st:
                if not torch.is_tensor(S):
                    continue
                v = S[0].float()
                if v.dim() > 2:          # P0.26 矩阵海：[n,ds,ds] -> [n,ds*ds]
                    v = v.reshape(v.shape[0], -1)
                vn = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
                C = vn @ vn.T
                m = C.shape[0]
                off = torch.stack([C[i, j] for i in range(m) for j in range(i + 1)])
                lw = lw + torch.clamp(off - thr, min=0.0).pow(2).mean()
                n_states += 1
            A = c._saved["A_r"]
            p = A.clamp_min(1e-30)
            ent = ent + (-(p.log() * p).sum(-1)).mean()
            v = c._saved["S"][0].float()
            if v.dim() > 2:              # P0.26 矩阵海
                v = v.reshape(v.shape[0], -1)
            vn = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
            C = vn @ vn.T
            m = C.shape[0]
            div = div + torch.stack([C[i, j] for i in range(m) for j in range(i + 1)]).mean()
            n += 1
        n = max(1, n)
        # L_write accumulates over K+1 states per cell but the divisor used to be the
        # CELL count (n), so the returned value was (K+1) times a per-state mean.
        # Measured before the fix (2 cells, K in {2,4}): K=2 -> lw 1.4579 vs per-state
        # mean 0.4833 (ratio 3.02 = K+1); K=4 -> lw 2.4159 vs 0.4805 (ratio 5.03).
        # The consequence is not cosmetic: the effective weight on the write
        # regulariser was 0.5*(K+1), so two runs with different K regularised the
        # write 1.7x differently. Divide by the number of states actually summed.
        # Releases the live list on the way out: it exists only for this loss.
        for c in self.sea_cells:
            c._saved.pop("states_live", None)
        n_states = max(1, n_states)
        return lw / n_states, ent / n, div / n


