"""oc_mem.py -- the OC memory as a reusable module, with the write/read parameters that
were MEASURED today rather than chosen by preference.

What the measurements say, and where each number comes from:

  capacity is exactly ds, as a hard step            n5: K=ds -> 1.000, K=ds+1 -> drops
                                                     for ds = 32/64/128 alike
  keys must be orthonormal up to K=ds               n5: orth_err = 0 for K<=ds, 1.0 beyond
  the wall is rank(M) <= ds, not the readout        n7: gram, pseudo-inverse and L1 sparse
                                                     all land within 0.04 of each other at
                                                     K>ds, so no addressing trick helps
  beyond ds, DIFF write beats INST                  n8: exact(K=128) 0.906 (diff,a>=0.99)
                                                     vs 0.875 (inst) - a 3pp buffer, not a
                                                     new capacity class
  value content survives even when addressing fails  n6: cos 0.93-0.97 at K up to 3*ds while
                                                     exact fell to 0.35

So this module encodes the honest envelope:
    K <= ds   exact           (the operating range)
    K <= 2ds  buffered, ~0.9  (DIFF only; usable but not exact)
    K >  2ds  not supported by this state size -- caller must add slots or raise ds

Design choices with a reason attached:

  * keys are unit one-hot for i < ds, folded-but-unit beyond. n5 showed that the folding
    is what breaks orthonormality, and that orthonormality is the whole game.
  * write mode defaults to DIFF with a=0.999 because n8 measured it as the only mode
    that keeps 0.9 in the 1x..2x overflow region.
  * readout defaults to the Gram closed form. n7 showed it is never worse than the
    alternatives, and n6 showed the residual failure is rank, not conditioning.
  * the module REPORTS its own overflow status instead of silently degrading, because
    the previous session's worst failures were silent ones (a branch that never ran,
    an UNK that swallowed the key).
"""
from __future__ import annotations

import torch

# measured optimum from n8: diff@0.99 and diff@0.999 both gave exact 0.906 at K=128
DEFAULT_ALPHA = 0.999
DEFAULT_MODE = "diff"


def unit_code(i: int, ds: int, device="cuda"):
    """Unit-norm code for item index i.

    Orthonormal while i < ds (this is the regime where exact recall is 1.000 per n5).
    Beyond ds the code must fold, and the ORIGINAL folding was broken: it added
    0.5/(1+i//(ds*ds)) to position i%ds and separately to position (i//ds)%ds, so whenever
    those two indices coincided -- i.e. i = r*(ds+1) -- both contributions landed on the
    same coordinate and the vector was EXACTLY unit_code(r) after normalisation. Measured:
    unit_code(65) == unit_code(1) bit-for-bit at ds=64, likewise 130==2, 195==3. That is an
    alias, not "lost orthogonality", and it made K=ds+1 read as still exact.

    The fix keeps the property the docstring claimed: the folded code is unit norm and
    still deterministic, but the extra component is written to a coordinate that is never
    the primary one, so no i >= ds can equal a code for i < ds.
    """
    v = torch.zeros(ds, device=device)
    if i < ds:
        v[i] = 1.0
        return v
    primary = i % ds
    # choose a secondary coordinate that differs from `primary`; with ds >= 2 one always
    # exists, and using (primary + 1 + i//ds) % ds keeps it deterministic but distinct
    secondary = (primary + 1 + (i // ds)) % ds
    v[primary] = 1.0
    v[secondary] += 0.5 / (1 + i // (ds * ds))
    return v / v.norm()


class OCMemory:
    """One matrix state, written in one pass, read with the closed form.

    Usage:
        mem = OCMemory(ds=64)
        mem.write(keys, values)        # keys/values: list of ints or [N, ds] tensors
        idx, cos = mem.read(key)       # nearest stored item
        mem.status()                   # capacity envelope + whether it is overflowing
    """

    def __init__(self, ds: int = 64, slots: int = 1, mode: str = DEFAULT_MODE,
                 alpha: float = DEFAULT_ALPHA, device: str = "cuda"):
        self.ds = int(ds)
        self.slots = int(slots)
        self.mode = mode
        self.alpha = float(alpha)
        self.device = device
        self.M = None
        self.K = None
        self.V = None
        self.n_written = 0

    # ---------------------------------------------------------------- writing
    def write(self, keys, values):
        """One-pass write. keys/values are ints (indexed through unit_code) or tensors.

        DIFF mode stores v_t - v_{t-1}, which n8 measured as the only mode keeping
        exact ~0.9 in the ds..2ds overflow region. With a single item there is nothing
        to difference against, so the first item is stored as-is.
        """
        K = (torch.stack([unit_code(int(k), self.ds, self.device) for k in keys])
             if not torch.is_tensor(keys) else keys.to(self.device))
        V = (torch.stack([unit_code(int(v), self.ds, self.device) for v in values])
             if not torch.is_tensor(values) else values.to(self.device))
        T = K.shape[0]
        if self.mode == "diff" and T > 1:
            prev = torch.cat([torch.zeros_like(V[:1]), V[:-1]], dim=0)
            Vs = V - prev
        elif self.mode == "mean":
            Vs = torch.cumsum(V, dim=0) / torch.arange(1, T + 1, device=V.device).view(-1, 1)
        else:
            Vs = V
        w = torch.tensor([self.alpha ** (T - 1 - t) for t in range(T)], device=V.device)
        M = torch.zeros(self.ds, self.ds, device=V.device)
        for t in range(T):
            M = M + w[t] * torch.outer(Vs[t], K[t])
        self.M, self.K, self.V = M, K, V
        self.n_written = T
        return self

    def append(self, key, value):
        """Write one more item onto the existing state (used when a new block starts)."""
        k = unit_code(int(key), self.ds, self.device).unsqueeze(0)
        v = unit_code(int(value), self.ds, self.device).unsqueeze(0)
        if self.M is None:
            self.M = torch.outer(v[0], k[0])
            self.K, self.V = k, v
        else:
            self.M = self.alpha * self.M + torch.outer(v[0], k[0])
            self.K = torch.cat([self.K, k], 0)
            self.V = torch.cat([self.V, v], 0)
        self.n_written += 1
        return self

    # ---------------------------------------------------------------- reading
    def read_with_table(self, key, eps: float = 1e-6):
        """UPPER BOUND, not a state-only read. Keeps the [T,ds] key/value table.

        Gram closed form: V_all = (M K^T) G^-1, then cosine against M @ q. n7 measured
        this as the best of the three candidates at every K tested.

        Be explicit about what this measures: `K` and `V` are the tables the writer
        kept on the instance, so this is a LOOKUP + matrix by-pass, not a read of M
        alone. Measured on the pre-split code: setting M := 0 and calling read() did
        not fail -- it returned (0, 0.0), because the zero state contributes nothing
        and only the table was left deciding. Any capacity claim of the form
        "the state holds ds items" that was measured through this path therefore
        also credits the table.
        """
        if self.M is None:
            raise RuntimeError("read_with_table() called before write()")
        if self.K is None:
            raise RuntimeError("read_with_table() needs the key table; this OCMemory "
                               "was built without one (use read_state_only())")
        q = (unit_code(int(key), self.ds, self.device) if not torch.is_tensor(key)
             else key.to(self.device))
        T = self.K.shape[0]
        G = self.K @ self.K.T + eps * torch.eye(T, device=self.device)
        Vall = (self.M @ self.K.T) @ torch.linalg.inv(G)      # [ds, T]
        vhat = self.M @ q
        sims = torch.nn.functional.cosine_similarity(vhat.unsqueeze(0), Vall.T, dim=1)
        j = int(sims.argmax())
        return j, float(sims[j])

    def read_state_only(self, key, eps: float = 1e-6):
        """State-only read: uses M and the VALUE codebook, nothing else.

        The previous single `read()` took its candidates from the writer's retained
        key/value tables, so it could answer with M == 0 (measured: returned (0, 0.0)
        instead of failing). This variant removes the by-pass:

            probe   = M @ q                     # the state's response to the query key
            cand_k  = M @ e_k for every value code e_k

        i.e. the read maps a key to a value through M TWICE -- once through the query,
        once through each candidate -- so what it measures is the state's own rank,
        not the table's contents. Returns (index, cosine, margin) where `margin` is
        best - second_best cosine; a state that carries no information (M == 0, or a
        rank-saturated M where every candidate is identical) has margin ~0 and this
        function reports that instead of returning a confident-looking index.

        `n_candidates` bounds the codebook scan; it defaults to the number of items
        ever written (the reachable range for this state), not an unbounded 2**k.

        WHAT THIS CANNOT TELL YOU. Because the candidates are VALUE codes, the
        comparison is between M@q and M@e_k, and with M = sum_t w_t v_t k_t^T and
        one-hot keys that is sum_k w_k v_k (k_t^T e_k = delta_tk). So this read tests
        whether the state still carries the VALUE direction; it never exercises the
        key algebra. Measured on the module's own demo: at ds=64, K=128 the table read
        falls to 0.836 while this one still reports 1.000, and that gap is exactly the
        key aliasing this read cannot see. Use read_with_table() to measure addressing,
        and this one to measure what the state actually still contains.
        """
        if self.M is None:
            raise RuntimeError("read_state_only() called before write()")
        M = self.M
        if not torch.is_tensor(M) or float(M.abs().sum()) == 0.0:
            raise RuntimeError(
                "read_state_only(): the state M is exactly zero, so it carries no "
                "addressable item. Refusing to return a garbage index "
                "(the old read() returned (0, 0.0) here).")
        q = (unit_code(int(key), self.ds, self.device) if not torch.is_tensor(key)
             else key.to(self.device))
        probe = M @ q
        if float(probe.norm()) == 0.0:
            raise RuntimeError(
                "read_state_only(): M @ q is exactly zero for this query key -- the "
                "state has no response to it, so no index is defensible.")
        n_cand = max(1, int(self.n_written))
        codes = torch.stack([unit_code(i, self.ds, self.device) for i in range(n_cand)])
        cand = (M @ codes.T).T                                # [n_cand, ds]
        # cosine_similarity is 0 for a zero candidate in torch, which would make a dead
        # candidate look like an orthogonal (i.e. benign) one; drop the all-zero rows and
        # remember their indices so nothing silently wins.
        alive = cand.norm(dim=1) > 0
        if not bool(alive.any()):
            raise RuntimeError("read_state_only(): every candidate read M @ e_k is "
                               "zero; the state cannot address any stored value.")
        idx_alive = torch.nonzero(alive, as_tuple=False).flatten()
        sims = torch.nn.functional.cosine_similarity(probe.unsqueeze(0),
                                                    cand[idx_alive], dim=1)
        order = torch.argsort(sims, descending=True)
        best = order[0]
        j = int(idx_alive[best])
        margin = (float(sims[order[0]] - sims[order[1]]) if order.numel() > 1
                  else float("nan"))
        return j, float(sims[best]), margin

    def read(self, key, eps: float = 1e-6):
        """Deprecated alias of read_with_table() (the historical, table-dependent read).

        Kept so existing callers keep their measured behaviour; every caller that is
        reasoning about STATE capacity should call read_state_only() instead, and any
        number produced through this alias is an upper bound that includes the table.
        """
        return self.read_with_table(key, eps=eps)


    # ---------------------------------------------------------------- reporting
    def status(self):
        """Capacity envelope for THIS state size, based on n5/n7/n8.

        The overflow figure is a RANGE, not a point, because it depends on how keys and
        values relate:
            n8 measured 0.906 at K=128, ds=64 with keys and values drawn independently
            (keys = token_seq, values = a permuted copy)
            this module measured 0.867 (ds=64, K=128) and 0.750 (ds=64, K=96) when keys
            and values are IDENTICAL sequences (k_i = v_i), which makes M symmetric and
            adds coupling
        So reporting a single expected number would be wrong in exactly the way that has
        bitten this project repeatedly: a number carried over from a different setup.
        """
        n = self.n_written
        if n <= self.ds:
            zone, lo, hi = "exact", 1.0, 1.0
        elif n <= 2 * self.ds:
            if self.mode == "diff":
                zone, lo, hi = "overflow_ok", 0.75, 0.91
            else:
                zone, lo, hi = "overflow_weak", 0.40, 0.88
        else:
            zone, lo, hi = "beyond_state", None, None
        return {"ds": self.ds, "slots": self.slots, "mode": self.mode,
                "alpha": self.alpha, "written": n,
                "exact_capacity": self.ds, "zone": zone,
                "expected_exact_range": (lo, hi),
                "range_note": "range depends on key/value independence; exact zone is exact",
                "params_per_item": self.slots * self.ds}

    def rank(self) -> int:
        if self.M is None:
            return 0
        S = torch.linalg.svdvals(self.M)
        return int((S / (S[0] + 1e-12) > 1e-6).sum())


if __name__ == "__main__":
    for ds in (64, 128):
        mem = OCMemory(ds=ds, device="cpu")
        for n in (ds // 2, ds, int(ds * 1.5), 2 * ds):
            keys = list(range(n))
            vals = list(range(n))
            mem.write(keys, vals)
            hit = sum(1 for i in range(n) if mem.read_with_table(i)[0] == i)
            # the state-only read is the honest number: it may not answer at all
            so_hit = so_fail = 0
            for i in range(n):
                try:
                    if mem.read_state_only(i)[0] == i:
                        so_hit += 1
                except RuntimeError:
                    so_fail += 1
            st = mem.status()
            print("ds=%-4d K=%-4d table %.3f | state-only %.3f (refused %d) | rank %-3d"
                  " | zone %-14s expected %s"
                  % (ds, n, hit / n, so_hit / n, so_fail, mem.rank(), st["zone"],
                     st["expected_exact_range"]))
