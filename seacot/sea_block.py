"""Full-graph sea recurrence block with switchable write interfaces (P5).

write_mode:
  "legacy"      : S0 = softmax(S_init Kw^T) Vw + S_init          (P2b, default, unchanged)
  "input_init"  : S_init = W_init mean_t(H) + b_init, then legacy-style attend
  "multi_query" : 8 slot queries + W_bias mean_t(H), each attends H
  "token_soft"  : token_repr = CrossAttn(H,H); 8 input-dependent queries soft-assign tokens

Recurrence: E = softmax(QK^T / sqrt(d)) with no mask/top-k/dropout; optional 2D rotation
(use_rot) inside the update. Everything in fp32; callers cast at the boundary.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .rot_block import RotationGate, rotate_planes


class RMSNormFP32(nn.Module):
    """RMSNorm with learnable gamma only; fp32 math, eps=1e-6."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return xf * torch.rsqrt(var + self.eps) * self.weight.float()


class SeaBlock(nn.Module):
    def __init__(self, d_model: int = 896, n_slots: int = 8, d_slot: int = 128,
                 K: int = 4, init_std: float = 0.02):
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.d_slot = d_slot
        self.K = K
        self.scale = 1.0 / math.sqrt(d_slot)

        # legacy write interface: H -> S0
        self.wk_w = nn.Linear(d_model, d_slot, bias=False)
        self.wv_w = nn.Linear(d_model, d_slot, bias=False)
        self.s_init = nn.Parameter(torch.randn(n_slots, d_slot) * init_std)

        # scheme 1: input-dependent init
        self.w_init = nn.Linear(d_model, n_slots * d_slot, bias=False)
        self.b_init = nn.Parameter(torch.zeros(n_slots, d_slot))

        # schemes 2/3: slot queries + input bias
        self.q_slot = nn.Parameter(torch.randn(n_slots, d_slot) * init_std)
        self.w_bias = nn.Linear(d_model, d_slot, bias=False)

        # scheme 3: token-level cross-attention
        self.wq_t = nn.Linear(d_model, d_slot, bias=False)
        self.wk_t = nn.Linear(d_model, d_slot, bias=False)
        self.wv_t = nn.Linear(d_model, d_slot, bias=False)

        self.write_mode = "legacy"

        # full-graph recurrence
        self.wq = nn.Linear(d_slot, d_slot, bias=False)
        self.wk = nn.Linear(d_slot, d_slot, bias=False)
        self.wv = nn.Linear(d_slot, d_slot, bias=False)
        self.wg = nn.Linear(2 * d_slot, d_slot, bias=True)
        self.ln = nn.LayerNorm(d_slot)
        self.e_id = nn.Parameter(torch.randn(n_slots, d_slot) * init_std)

        # P5c1 update rule: slot-specific QKV + RMSNorm + multiplicative identity gate
        self.update_mode = "legacy"          # "legacy" | "p5c1"
        self.use_rmsnorm = False
        self.rmsnorm = RMSNormFP32(d_slot, eps=1e-6)
        self.qk_norm = False
        self.use_s0_norm = False
        self.qk_gamma = nn.Parameter(torch.ones(1))
        self.rmsnorm_s0 = RMSNormFP32(d_slot, eps=1e-6)
        self.wq_slot = nn.Parameter(torch.empty(n_slots, d_slot, d_slot))
        self.wk_slot = nn.Parameter(torch.empty(n_slots, d_slot, d_slot))
        self.wv_slot = nn.Parameter(torch.empty(n_slots, d_slot, d_slot))
        for w in (self.wq_slot, self.wk_slot, self.wv_slot):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))

        # read interface: S_K -> residual stream
        self.wq_r = nn.Linear(d_model, d_slot, bias=False)
        self.wv_r = nn.Linear(d_slot, d_slot, bias=False)
        self.wo_r = nn.Linear(d_slot, d_model, bias=False)
        nn.init.zeros_(self.wo_r.weight)
        self.alpha_r = nn.Parameter(torch.tensor(-8.0))
        self.C = None

        # P5d3b mixed-query readout: Q = [H ; RMSNorm(mean_pool(S_K))*s_pool] W
        # (kept off by default so all older checkpoints/paths are unchanged)
        self.readout_mix = False
        self.wq_r_mix = nn.Linear(d_model + d_slot, d_slot, bias=False)
        nn.init.zeros_(self.wq_r_mix.weight)
        self.rmsnorm_pool = RMSNormFP32(d_slot, eps=1e-6)
        self.s_pool = nn.Parameter(torch.tensor(1.0))
        self.h_dropout_p = 0.0        # per-token dropout on the concat-H component
        self.h_dropout_eval = False   # allow dropout during eval (ablation only)
        self.h_calib = 1.0            # eval calibration factor on the concat-H component
        # P5d3c2: RMSNorm + learnable scale on R before injection (norm over d_model)
        self.readout_normR = False
        self.rmsnorm_R = RMSNormFP32(d_model, eps=1e-6)
        self.s_R = nn.Parameter(torch.tensor(1.0))
        # P5d3c3: token-level S_K injection (S_token -> Q_r, K_r/V_r from S_K)
        self.readout_token = False
        self.wk_r = nn.Linear(d_slot, d_slot, bias=False)
        self.rmsnorm_stok = RMSNormFP32(d_slot, eps=1e-6)
        self.alpha_stok = nn.Parameter(torch.tensor(2.0))
        self.last_R_mid = None
        self.last_R_centered = None
        self.last_A_tok = None
        self.last_A_r = None
        # P5d3c4: attention temperature on the readout (tau), optional EMA centering
        self.ar_temp = 1.0                 # used when ar_temp_learnable is False
        self.ar_logtemp = nn.Parameter(torch.zeros(()))
        self.ar_temp_learnable = False
        self.readout_stateq = False        # "state queries context": Q from S, K/V from H
        self.r_center = False              # subtract running mean of R before W_o
        self.r_ema_mom = 0.99
        self.register_buffer("r_mean_ema", torch.zeros(d_slot))
        # P5d3c5: explicit state readout (beta curriculum) + auxiliary state head
        self.use_state_readout = False
        self.w_state = None                # d_slot -> d_slot, zero init (lazy)
        self.w_lm_state = None             # d_slot -> vocab, training-only aux head (lazy)
        self.beta_state = nn.Parameter(torch.zeros(()))
        self.beta_override = None          # eval ablation: force beta to this float
        self.last_R_state = None
        self.last_R_ctx = None
        # P5d3c6: ablation switches (all default off => P5d3c5 behaviour)
        self.spool_override = None         # [1,ds] frozen S_pool (eval ablation)
        self.state_inject = True           # False: physically drop beta*R_state from R
        self.use_pool_q = False            # scale the S_pool segment before W_q^r
        self.s_pool_q = nn.Parameter(torch.tensor(1.0))
        self.v_state_override = None       # [1,N,ds] frozen state for the readout VALUES
        # P5d3c7: readout simplification / value-path probes (default off)
        self.ar_uniform = False            # A_r -> uniform over slots
        self.v_direct_beta = 0.0           # add beta_v * mean_pool(wv_r(S)) to R

        # stop-head interface only
        self.stop_head = nn.Sequential(
            nn.Linear(d_slot, 64), nn.GELU(), nn.Linear(64, 1))

        # optional 2D plane rotation inside the recurrence
        self.rot = RotationGate(d_slot)
        self.use_rot = False
        self.rot_variant = "A"

    # ---------------- write interfaces ----------------
    def _mean_h(self, Hf, prompt_mask):
        if prompt_mask is None:
            return Hf.mean(dim=1)
        m = prompt_mask[:, :, None].float()
        return (Hf * m).sum(dim=1) / (m.sum(dim=1) + 1e-6)

    def write_state(self, Hf: torch.Tensor, prompt_mask=None) -> torch.Tensor:
        """Hf: [B,T,d_model] fp32. Returns S0: [B,N,ds] fp32."""
        S0 = self._write_state_raw(Hf, prompt_mask)
        if self.use_s0_norm:
            S0 = self.rmsnorm_s0(S0)
        return S0

    def _write_state_raw(self, Hf: torch.Tensor, prompt_mask=None) -> torch.Tensor:
        B, T, _ = Hf.shape
        Kw = self.wk_w(Hf)
        Vw = self.wv_w(Hf)

        if self.write_mode == "legacy":
            S = self.s_init.unsqueeze(0).expand(B, -1, -1).contiguous()
            scores = torch.einsum("bnd,btd->bnt", S, Kw) * self.scale
            if prompt_mask is not None:
                scores = scores.masked_fill(~prompt_mask[:, None, :], -1e4)
            A = torch.softmax(scores, dim=-1)
            return S + torch.einsum("bnt,btd->bnd", A, Vw)

        mean_h = self._mean_h(Hf, prompt_mask)

        if self.write_mode == "input_init":
            S = self.w_init(mean_h).reshape(B, self.n_slots, self.d_slot) + self.b_init
            scores = torch.einsum("bnd,btd->bnt", S, Kw) * self.scale
            if prompt_mask is not None:
                scores = scores.masked_fill(~prompt_mask[:, None, :], -1e4)
            A = torch.softmax(scores, dim=-1)
            return S + torch.einsum("bnt,btd->bnd", A, Vw)

        if self.write_mode == "multi_query":
            Q = self.q_slot.unsqueeze(0) + self.w_bias(mean_h).unsqueeze(1)   # [B,N,ds]
            scores = torch.einsum("bnd,btd->bnt", Q, Kw) * self.scale
            if prompt_mask is not None:
                scores = scores.masked_fill(~prompt_mask[:, None, :], -1e4)
            A = torch.softmax(scores, dim=-1)                                # fp32 softmax
            return torch.einsum("bnt,btd->bnd", A, Vw)

        if self.write_mode == "token_soft":
            # token-level cross-attention (fp32, explicit scale for bf16 safety)
            Qt = self.wq_t(Hf)
            Kt = self.wk_t(Hf)
            Vt = self.wv_t(Hf)
            S_tok = torch.einsum("btd,bsd->bts", Qt, Kt) * self.scale       # [B,T,T]
            S_tok = torch.softmax(S_tok, dim=-1)
            token_repr = torch.einsum("bts,bsd->btd", S_tok, Vt)            # [B,T,ds]
            Q = self.q_slot.unsqueeze(0) + self.w_bias(mean_h).unsqueeze(1)  # [B,N,ds]
            scores = torch.einsum("bnd,btd->bnt", Q, token_repr) * self.scale
            if prompt_mask is not None:
                scores = scores.masked_fill(~prompt_mask[:, None, :], -1e4)
            A = torch.softmax(scores, dim=-1)
            return torch.einsum("bnt,btd->bnd", A, token_repr)

        raise ValueError("unknown write_mode: %r" % (self.write_mode,))

    # ---------------- recurrence ----------------
    def _recur(self, S: torch.Tensor, collect_states: bool = False,
               collect_logits: bool = False, n_steps: int | None = None):
        """Run the recurrence. n_steps overrides K (used for intermediate-step readout)."""
        Es = []
        logits_list = []
        states = [S]
        for _ in range(self.K if n_steps is None else int(n_steps)):
            if self.update_mode == "p5c1":
                Q = torch.einsum("bnd,nde->bne", S, self.wq_slot)
                Kk = torch.einsum("bnd,nde->bne", S, self.wk_slot)
                V = torch.einsum("bnd,nde->bne", S, self.wv_slot)
                if self.qk_norm:
                    Q = Q / (Q.norm(dim=-1, keepdim=True) + 1e-6)
                    Kk = Kk / (Kk.norm(dim=-1, keepdim=True) + 1e-6)
                    logits = self.qk_gamma * torch.einsum("bnd,bmd->bnm", Q, Kk)
                else:
                    logits = torch.einsum("bnd,bmd->bnm", Q, Kk) * self.scale
                E = torch.softmax(logits, dim=-1)
                U = torch.einsum("bnm,bmd->bnd", E, V)
                g = torch.sigmoid(self.wg(torch.cat([S, U], dim=-1)))
                pre = S + g * U
                S = self.rmsnorm(pre) if self.use_rmsnorm else self.ln(pre)
                S = S * (1.0 + torch.tanh(self.e_id))          # multiplicative identity
            else:
                Q = self.wq(S)
                Kk = self.wk(S)
                V = self.wv(S)
                logits = torch.einsum("bnd,bmd->bnm", Q, Kk) * self.scale
                E = torch.softmax(logits, dim=-1)
                U = torch.einsum("bnm,bmd->bnd", E, V)
                g = torch.sigmoid(self.wg(torch.cat([S, U], dim=-1)))
                if self.use_rot:
                    theta = self.rot(S, U)
                    if self.rot_variant == "A":
                        S = self.ln(S + rotate_planes(g * U, theta) + self.e_id)
                    elif self.rot_variant == "B":
                        S = self.ln(rotate_planes(S, theta) + g * U + self.e_id)
                    else:
                        raise ValueError("unknown rot_variant: %r" % (self.rot_variant,))
                else:
                    S = self.ln(S + g * U + self.e_id)
            Es.append(E)
            if collect_logits:
                logits_list.append(logits)
            if collect_states:
                states.append(S)
        if collect_states and collect_logits:
            return S, Es, states, logits_list
        if collect_states:
            return S, Es, states
        if collect_logits:
            return S, Es, logits_list
        return S, Es

    def readout(self, Hf: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """Read interface: cross-attend tokens of Hf onto state S. Returns R [B,T,d_model].

        Shared by the default forward (S=S_K) and by P5d2b intermediate supervision
        (S=S_k, k<K); the same readout parameters are reused, no new parameters.
        P5d3b: readout_mix=True switches to the mixed query [H ; pooled S].
        P5d3c3: readout_token=True (takes precedence) switches to the token-level
        S_token injection with K_r/V_r derived from S."""
        if self.readout_stateq:
            return self._readout_state_query(Hf, S)
        if self.readout_token:
            return self._readout_token(Hf, S)
        if self.readout_mix:
            return self._readout_mix(Hf, S)
        Qr = self.wq_r(Hf)
        A_r = torch.softmax(torch.einsum("btd,bnd->btn", Qr, S) * self.scale, dim=-1)
        return self.wo_r(torch.einsum("btn,bnd->btd", A_r, self.wv_r(S)))

    def _pool_scale(self, S: torch.Tensor) -> torch.Tensor:
        if self.spool_override is not None:
            return self.spool_override.to(dtype=S.dtype, device=S.device).expand(S.shape[0], -1)
        return self.rmsnorm_pool(S.mean(dim=1)) * self.s_pool          # [B,d_slot]

    def _pool_scale_q(self, S: torch.Tensor) -> torch.Tensor:
        sp = self._pool_scale(S)
        if self.use_pool_q:
            sp = sp * self.s_pool_q
        return sp

    def _tau(self):
        """Readout attention temperature: learnable exp(logtau) when enabled."""
        if self.ar_temp_learnable:
            return torch.exp(self.ar_logtemp)
        return float(self.ar_temp)

    def _center_R(self, R_mid: torch.Tensor) -> torch.Tensor:
        """P5d3c4: subtract the running (EMA) cross-sample mean of R before W_o."""
        if not self.r_center:
            return R_mid
        m = self.r_mean_ema.to(R_mid.dtype)
        if self.training:
            with torch.no_grad():
                self.r_mean_ema.mul_(self.r_ema_mom).add_(
                    (1.0 - self.r_ema_mom) * R_mid.detach().mean(dim=(0, 1)))
        return R_mid - m

    def _readout_state_query(self, Hf: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """P5d3c4a zero-cost probe: the state queries the context (no H in the query).

        Q_r = pool(S) @ W_q^state (the state block of wq_r_mix), K_r = wk_t(H),
        V_r = wv_t(H); attention is token-independent, so R is one vector per sample
        broadcast over the sequence.
        """
        B, T, _ = Hf.shape
        Sp = self._pool_scale(S).unsqueeze(1)                       # [B,1,ds]
        zeros = torch.zeros(B, 1, self.d_model, dtype=Sp.dtype, device=Sp.device)
        Q = self.wq_r_mix(torch.cat([zeros, Sp], dim=-1))           # [B,1,ds]
        Kt = self.wk_t(Hf)                                          # [B,T,ds]
        Vt = self.wv_t(Hf)
        A = torch.softmax(torch.einsum("bod,btd->bot", Q, Kt) * self.scale * self._tau(),
                          dim=-1)                                   # [B,1,T]
        R_mid = torch.einsum("bot,btd->bod", A, Vt)                 # [B,1,ds]
        self.last_A_r = A
        self.last_R_mid = R_mid
        R_mid = self._center_R(R_mid)
        self.last_R_centered = R_mid
        R = self.wo_r(R_mid)
        self.last_R_raw = R
        if self.readout_normR:
            R = self.rmsnorm_R(R) * self.s_R
        return R.expand(-1, T, -1)

    def enable_state_readout(self, vocab_size: int = 151936):
        """P5d3c5: lazily create W_state (zero init) and the training-only aux LM head."""
        if self.w_state is None:
            self.w_state = nn.Linear(self.d_slot, self.d_slot, bias=False).to(
                self.s_init.device, dtype=torch.float32)
            nn.init.zeros_(self.w_state.weight)
        if self.w_lm_state is None:
            self.w_lm_state = nn.Linear(self.d_slot, vocab_size, bias=False).to(
                self.s_init.device, dtype=torch.float32)
            nn.init.normal_(self.w_lm_state.weight, std=0.02)
        self.use_state_readout = True
        return self.w_state, self.w_lm_state

    def beta_value(self):
        """Current beta: the ablation override if set, else the learnable scalar."""
        if self.beta_override is not None:
            return float(self.beta_override)
        return self.beta_state

    def _readout_mix(self, Hf: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """Q = concat(H_dropped_or_calibrated, RMSNorm(mean_pool(S))*s_pool) @ W_q^r.

        The dropout / calibration applies ONLY to the concat-H component; the
        residual path H' = H + tanh(alpha)*R keeps the untouched H.
        """
        Hq = Hf
        p = float(self.h_dropout_p)
        if p > 0.0 and (self.training or self.h_dropout_eval):
            keep = (torch.rand_like(Hf) >= p).to(Hf.dtype)   # no rescaling
            Hq = Hf * keep
        if float(self.h_calib) != 1.0:
            Hq = Hq * float(self.h_calib)
        Sp = self._pool_scale_q(S).unsqueeze(1).expand(-1, Hf.shape[1], -1)
        Q = self.wq_r_mix(torch.cat([Hq, Sp], dim=-1))
        A_r = torch.softmax(torch.einsum("btd,bnd->btn", Q, S) * self.scale * self._tau(),
                            dim=-1)
        if self.ar_uniform:
            A_r = torch.full_like(A_r, 1.0 / A_r.shape[-1])
        R_mid = torch.einsum("btn,bnd->btd", A_r, self.wv_r(
            S if self.v_state_override is None else
            self.v_state_override.to(dtype=S.dtype, device=S.device).expand(S.shape[0], -1, -1)))
        self.last_A_r = A_r
        self.last_R_mid = R_mid
        self.last_R_ctx = R_mid
        if self.use_state_readout and self.w_state is not None:
            Sp = self._pool_scale(S)                                  # [B,ds]
            R_state = self.w_state(Sp)                                # [B,ds]
            self.last_R_state = R_state
            if self.state_inject:
                b = self.beta_override if self.beta_override is not None else self.beta_state
                R_mid = R_mid + b * R_state.unsqueeze(1)
        if self.v_direct_beta:
            vpool = self.wv_r(S).mean(dim=1, keepdim=True)            # [B,1,ds]
            R_mid = R_mid + float(self.v_direct_beta) * vpool
        R_mid = self._center_R(R_mid)
        self.last_R_centered = R_mid
        R = self.wo_r(R_mid)
        self.last_R_raw = R
        if self.readout_normR:
            R = self.rmsnorm_R(R) * self.s_R
        return R

    def _readout_token(self, Hf: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """P5d3c3 token-level readout: every token gets its own S_K summary.

        S_token = RMSNorm_stok( softmax(wq_r(H) S^T / sqrt(d)) S )   [B,T,d_slot]
        Q_r     = concat(H, alpha_stok * S_token) @ W_q^r           [B,T,d_slot]
        K_r     = wk_r(S),  V_r = wv_r(S)
        A_r     = softmax(Q_r K_r^T / sqrt(d)),  R = A_r V_r        [B,T,d_slot]
        R_raw   = R @ W_o^T  ([B,T,d_model]); optional RMSNorm(R_raw) * s_R.

        With wk_r = I and the S_token block of W_q^r zeroed this reproduces the
        P5c1 readout exactly at init, so the switch itself costs no accuracy.
        """
        Hq = Hf
        p = float(self.h_dropout_p)
        if p > 0.0 and (self.training or self.h_dropout_eval):
            keep = (torch.rand_like(Hf) >= p).to(Hf.dtype)      # no rescaling
            Hq = Hf * keep
        if float(self.h_calib) != 1.0:
            Hq = Hq * float(self.h_calib)
        Qt = self.wq_r(Hq)                                     # [B,T,ds]
        A_tok = torch.softmax(torch.einsum("btd,bnd->btn", Qt, S) * self.scale, dim=-1)
        S_tok = self.rmsnorm_stok(torch.einsum("btn,bnd->btd", A_tok, S))
        Q = self.wq_r_mix(torch.cat([Hq, self.alpha_stok * S_tok], dim=-1))
        K = self.wk_r(S)
        V = self.wv_r(S)
        A_r = torch.softmax(torch.einsum("btd,bnd->btn", Q, K) * self.scale * self._tau(),
                            dim=-1)
        R = torch.einsum("btn,bnd->btd", A_r, V)                # [B,T,ds]
        self.last_R_mid = R
        self.last_A_tok = A_tok
        self.last_A_r = A_r
        R_c = self._center_R(R)
        self.last_R_centered = R_c
        R_raw = self.wo_r(R_c)
        self.last_R_raw = R_raw
        if self.readout_normR:
            R_raw = self.rmsnorm_R(R_raw) * self.s_R
        return R_raw

    def token_readout_parts(self, Hf: torch.Tensor, S: torch.Tensor):
        """Same math as _readout_token but returns (R_mid, S_token, A_tok, A_r).

        Used by probes/monitors; the readout parameters are shared, no new ones.
        """
        Qt = self.wq_r(Hf)
        A_tok = torch.softmax(torch.einsum("btd,bnd->btn", Qt, S) * self.scale, dim=-1)
        S_tok = self.rmsnorm_stok(torch.einsum("btn,bnd->btd", A_tok, S))
        Q = self.wq_r_mix(torch.cat([Hf, self.alpha_stok * S_tok], dim=-1))
        A_r = torch.softmax(torch.einsum("btd,bnd->btn", Q, self.wk_r(S))
                            * self.scale * self._tau(), dim=-1)
        R = torch.einsum("btn,bnd->btd", A_r, self.wv_r(S))
        return R, S_tok, A_tok, A_r

    @torch.no_grad()
    def readout_mix_contribution(self, Hf: torch.Tensor, S: torch.Tensor) -> float:
        """||R with a state-only query|| / ||R with the mixed query|| (S_K share of R)."""
        Sp = self._pool_scale(S).unsqueeze(1).expand(-1, Hf.shape[1], -1)

        def R_of(Hq: torch.Tensor) -> torch.Tensor:
            Q = self.wq_r_mix(torch.cat([Hq, Sp], dim=-1))
            A = torch.softmax(torch.einsum("btd,bnd->btn", Q, S) * self.scale, dim=-1)
            R = self.wo_r(torch.einsum("btn,bnd->btd", A, self.wv_r(S)))
            if self.readout_normR:
                R = self.rmsnorm_R(R) * self.s_R
            return R

        R_state = R_of(torch.zeros_like(Hf))
        R_mix = R_of(Hf)
        return float(R_state.norm() / (R_mix.norm() + 1e-12))

    def forward(self, H: torch.Tensor, prompt_mask: torch.Tensor | None = None,
                collect_E: bool = False, collect_states: bool = False):
        """H: [B,T,d_model] (any dtype). Returns (R, S_K, E_list[, states])."""
        Hf = H.float()
        S = self.write_state(Hf, prompt_mask)
        if collect_states:
            S, Es, states = self._recur(S, collect_states=True)
        else:
            S, Es = self._recur(S)

        R = self.readout(Hf, S)
        if collect_states:
            return R, S, (Es if collect_E else []), states
        return R, S, Es

    def gate_value(self) -> float:
        return float(torch.sigmoid(self.alpha_r).detach().cpu())

    def stop_logits(self, S: torch.Tensor) -> torch.Tensor:
        return self.stop_head(S.mean(dim=1)).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
