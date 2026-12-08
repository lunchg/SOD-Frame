"""SeaQwen: one frozen Qwen2.5 backbone + one SeaBlock, mounted with a single pre-hook.

Mount point: pre-hook on decoder layer `insert_layer + 1`; it receives H = output of layer
`insert_layer` ([B,T,896]) and returns H' = H + sigmoid(alpha_r) * R.

Teacher and student share this single model instance; only `sea_enabled` flips.
The hook runs with autograd enabled so the sea block trains while the backbone stays frozen.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM

from .sea_block import SeaBlock


class SeaQwen:
    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16,
                 device: str = "cuda", insert_layer: int = 12,
                 n_slots: int = 8, d_slot: int = 128, K: int = 4,
                 init_std: float = 0.02, local_files_only: bool = False):
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, local_files_only=local_files_only
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        self.d_model = cfg.hidden_size
        self.insert_layer = insert_layer

        self.sea = SeaBlock(self.d_model, n_slots, d_slot, K, init_std).to(self.device)

        self.sea_enabled = False
        self.capture_hidden = False
        self.captured_H = None
        self.prompt_mask = None          # [B,T] bool, True on prompt positions
        self.counters = {"hook_calls": 0, "sea_calls": 0, "sea_steps": 0}
        self.last_E = None
        self.last_R_max = None
        self.last_R = None               # [B,T,d_model] fp32, keeps graph for distill
        self.inject_R = None             # P5d2b: externally supplied readout R_k [B,T,d_model]
        self.inject_S = None             # P5d3a: externally supplied S_K (cross-sample shuffle)
        self.readout_variant = "orig"    # "orig" | "state_only" | "state_query"
        self.drop_residual = False       # P5d3a: H' = gate*R instead of H + gate*R
        self.last_inject_ratio = None    # mean|gate*R| / mean|H| diagnostic
        self._hook = None

    # ---------------- mounting ----------------
    def install_hook(self):
        if self._hook is not None:
            return
        target = self.model.model.layers[self.insert_layer + 1]
        self._hook = target.register_forward_pre_hook(self._pre_hook)

    def remove_hook(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def _pre_hook(self, module, args):
        self.counters["hook_calls"] += 1
        if self.capture_hidden:
            self.captured_H = args[0]
        if not self.sea_enabled:
            return None
        H = args[0]
        gate = torch.sigmoid(self.sea.alpha_r)
        if self.inject_R is not None:
            # P5d2b: inject an externally computed intermediate readout R_k.
            R = self.inject_R
            self.last_R = R
            self.last_R_max = float(R.abs().max().detach().cpu())
            self.last_inject_ratio = float(
                (gate * R).detach().abs().mean() / (H.float().abs().mean() + 1e-12))
            self.counters["sea_calls"] += 1
            self.counters["sea_steps"] += self.sea.K
            return self._mix(H, R, gate, args)
        if self.inject_S is not None:
            # P5d3a counterfactual 2: keep H_i, use another sample's S_K.
            S = self.inject_S.to(H.device)
            Hf = H.float()
            R = self.sea.readout(Hf, S)
            self.last_R = R
            self.last_S = S
            self.last_R_max = float(R.abs().max().detach().cpu())
            self.last_inject_ratio = float(
                (gate * R).detach().abs().mean() / (Hf.abs().mean() + 1e-12))
            self.counters["sea_calls"] += 1
            self.counters["sea_steps"] += self.sea.K
            return self._mix(H, R, gate, args)
        if self.readout_variant != "orig":
            # P5d3a counterfactual 1: state-only readout (token-independent R).
            Hf = H.float()
            S0 = self.sea.write_state(Hf, self.prompt_mask)
            S, Es = self.sea._recur(S0)
            R = self._variant_R(Hf, S)
            self.last_R = R
            self.last_S = S
            self.last_E = [e.detach() for e in Es]
            self.last_E_grad = Es
            self.last_R_max = float(R.abs().max().detach().cpu())
            self.last_inject_ratio = float(
                (gate * R).detach().abs().mean() / (Hf.abs().mean() + 1e-12))
            self.counters["sea_calls"] += 1
            self.counters["sea_steps"] += len(Es)
            return self._mix(H, R, gate, args)
        R, S, Es = self.sea(H, self.prompt_mask, collect_E=True)
        self.counters["sea_calls"] += 1
        self.counters["sea_steps"] += len(Es)
        self.last_E = [e.detach() for e in Es]
        self.last_E_grad = Es          # keeps graph for the entropy regularizer
        self.last_R = R
        self.last_S = S                # [B,N,ds] keeps graph for L_div
        self.last_R_max = float(R.abs().max().detach().cpu())
        self.last_inject_ratio = float(
            (gate * R).detach().abs().mean() / (H.float().abs().mean() + 1e-12))
        return self._mix(H, R, gate, args)

    def _mix(self, H, R, gate, args):
        """H' = H + gate*R  (or gate*R only when drop_residual is set)."""
        term = gate.to(H.dtype) * R.to(H.dtype)
        H_new = term if self.drop_residual else (H + term)
        return (H_new,) + tuple(args[1:])

    def _variant_R(self, Hf, S):
        """P5d3a counterfactual-1 readouts that take Q/K/V from S only.

        Any readout with Q,K,V all derived from S is token-independent, so it
        returns a per-sample vector broadcast over the sequence.
        state_only : R = wo_r(mean_n wv_r(S_n))            (no attention)
        state_query: A = softmax_n(wq_r(wo_r(S_n)) . S_m), R = wo_r(A wv_r(S))
        """
        T = Hf.shape[1]
        if self.readout_variant == "state_only":
            r = self.sea.wo_r(self.sea.wv_r(S).mean(dim=1))          # [B,d_model]
            return r.unsqueeze(1).expand(-1, T, -1)
        if self.readout_variant == "state_query":
            q = self.sea.wq_r(self.sea.wo_r(S))                      # [B,N,ds]
            logits = torch.einsum("bnd,bmd->bnm", q, S) * self.sea.scale
            A = torch.softmax(logits, dim=-1)
            Rs = self.sea.wo_r(torch.einsum("bnm,bmd->bnd", A, self.sea.wv_r(S)))
            return Rs.mean(dim=1, keepdim=True).expand(-1, T, -1)
        raise ValueError("unknown readout_variant: %r" % (self.readout_variant,))

    # ---------------- control ----------------
    def reset_counters(self):
        self.counters = {"hook_calls": 0, "sea_calls": 0, "sea_steps": 0}

    def enable_sea(self, prompt_mask):
        if prompt_mask is not None:
            self.prompt_mask = prompt_mask.to(self.device)
        self.sea_enabled = True

    def disable_sea(self):
        self.sea_enabled = False

    def trainable_parameters(self):
        return [p for p in self.sea.parameters() if p.requires_grad]

    def set_update(self, write_mode=None, update_mode=None, use_rmsnorm=None):
        if write_mode is not None:
            self.sea.write_mode = write_mode
        if update_mode is not None:
            self.sea.update_mode = update_mode
        if use_rmsnorm is not None:
            self.sea.use_rmsnorm = use_rmsnorm
        return self.sea.write_mode, self.sea.update_mode, self.sea.use_rmsnorm

    def set_rot(self, use: bool = True, variant: str = "A"):
        """Optional 2D plane rotation inside the sea recurrence (P4). Identity at init."""
        self.sea.use_rot = bool(use)
        self.sea.rot_variant = variant
        return self.sea.use_rot, self.sea.rot_variant

    def set_readout_variant(self, variant: str = "orig", drop_residual: bool = False):
        """P5d3a counterfactual-1 switches (inference only, no parameter change)."""
        if variant not in ("orig", "state_only", "state_query"):
            raise ValueError("unknown readout variant: %r" % (variant,))
        self.readout_variant = variant
        self.drop_residual = bool(drop_residual)
        return self.readout_variant, self.drop_residual

    # ---------------- forward ----------------
    def forward(self, input_ids, attention_mask=None, labels=None,
                past_key_values=None, use_cache=False):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          labels=labels, past_key_values=past_key_values,
                          use_cache=use_cache, return_dict=True)

    # ---------------- manual greedy (prefill sea ON, decode sea OFF) ----------------
    @torch.no_grad()
    def generate_greedy(self, prompt_ids, max_new_tokens=16, eos_id=None, use_sea=True):
        ids = prompt_ids
        pm = torch.ones_like(ids, dtype=torch.bool)
        if use_sea:
            self.enable_sea(pm)
        else:
            self.disable_sea()
        out = self.forward(ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        self.disable_sea()
        generated = [nxt]
        if eos_id is not None and int(nxt.item()) == int(eos_id):
            return torch.cat(generated, dim=1)
        for _ in range(max_new_tokens - 1):
            out = self.forward(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            if eos_id is not None and int(nxt.item()) == int(eos_id):
                break
        return torch.cat(generated, dim=1)
