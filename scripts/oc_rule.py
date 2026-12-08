"""oc_rule.py -- layer-1/layer-2 rule fitting with a cross-validated router.

n54-n59 measured the decision and this module is that measurement, implemented:

    a closed-form fit (one least-squares pass, zero gradients) wins at low dimension
    an MLP (gradient descent) wins at higher dimension
    choosing between them by dimension, density, or a solvability predictor all FAILED
    choosing by cross-validation on the training data worked: 93% correct pick,
      worst-case regret +0.05

So the router here is cross-validation and nothing else. It never looks at the test
targets, because it only refits on training data.

Usage:

    from oc_rule import RuleFitter
    rf = RuleFitter(d=64)
    rf.fit(X_train, y_train)          # X: [N, d], y: [N, 1]
    y_hat = rf.predict(X_new)
    rf.route                          # 'closed', 'mlp', or 'abstain'
    rf.diagnostics()                  # cv scores, chosen route, why

The caller is expected to check `route` before trusting the answer: an 'abstain' result
means both methods scored badly on the held-out fold, which n57/n58 showed is common for
hard problems and is the same safe failure n45 chose for ambiguity.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


def _count(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


class RuleFitter:
    """Fit a rule from examples, choosing closed form vs MLP by cross-validation.

    Parameters
    ----------
    d        input dimension
    n_basis  number of Fourier features for the closed-form path (its parameter count)
    abstain_rel
             if the best cross-validation score exceeds this, refuse to answer: the
             measured evidence is that a wrong answer costs more than no answer
    """

    def __init__(self, d: int, n_basis: int = 64, abstain_rel: float = 0.30,
                 seed: int = 0) -> None:
        self.d = d
        self.n_basis = n_basis
        self.abstain_rel = abstain_rel
        self.seed = seed
        self.route: Optional[str] = None
        self._cv: Tuple[float, float] = (math.inf, math.inf)
        self._closed = None
        self._mlp: Optional[nn.Module] = None
        self._y_mean = 0.0
        self._y_std = 1.0

    # ---------------- closed form ----------------
    def _make_basis(self):
        g = torch.Generator().manual_seed(self.seed + 1234)
        W = torch.randn(self.n_basis, self.d, generator=g) / max(1.0, self.d ** 0.5)
        P = torch.rand(self.n_basis, generator=g) * 6.283

        def B(X):
            return torch.sin(X @ W.T + P)

        return B

    def _fit_closed(self, X, y):
        B = self._make_basis()
        w = torch.linalg.lstsq(B(X), y).solution
        return lambda Z: B(Z) @ w

    # ---------------- mlp ----------------
    def _mlp_with_budget(self, target: int):
        """Build the MLP whose parameter count is closest to `target`; training happens
        in _fit_mlp so the same builder can be reused for the cross-validation fold."""
        best, best_net = None, None
        for width in range(2, 256, 2):
            net = nn.Sequential(nn.Linear(self.d, width), nn.Tanh(),
                                nn.Linear(width, width), nn.Tanh(),
                                nn.Linear(width, 1))
            p = _count(net)
            if best is None or abs(p - target) < abs(best - target):
                best, best_net = p, net
            if p > 4 * target:
                break
        return best_net, best

    def _fit_mlp(self, X, y, steps: int = 2500):
        net, _p = self._mlp_with_budget(self.n_basis)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            loss = ((net(X) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        return net

    # ---------------- public ----------------
    def fit(self, X: torch.Tensor, y: torch.Tensor) -> "RuleFitter":
        X = X.float()
        y = y.float().reshape(-1, 1)
        self._y_mean = float(y.mean())
        self._y_std = float(y.std().clamp_min(1e-9))
        yn = (y - self._y_mean) / self._y_std        # normalise the target

        n = X.shape[0]
        if n < 40:
            raise ValueError("need at least 40 samples to cross-validate (got %d)" % n)

        # ---- cross-validate on the training data only ----
        cut = int(n * 0.75)
        Xa, ya = X[:cut], yn[:cut]
        Xb, yb = X[cut:], yn[cut:]
        scale = float(yb.std().clamp_min(1e-9))

        cf = self._fit_closed(Xa, ya)
        cv_cf = float((cf(Xb) - yb).abs().mean()) / scale

        mlp = self._fit_mlp(Xa, ya)
        with torch.no_grad():
            cv_mlp = float((mlp(Xb) - yb).abs().mean()) / scale

        self._cv = (cv_cf, cv_mlp)
        best_score = min(cv_cf, cv_mlp)

        # ---- abstain when even the better method did badly ----
        if best_score > self.abstain_rel:
            self.route = "abstain"
            self._closed = None
            self._mlp = None
            return self

        # ---- refit the winner on ALL training data ----
        if cv_cf <= cv_mlp:
            self.route = "closed"
            self._closed = self._fit_closed(X, yn)
            self._mlp = None
        else:
            self.route = "mlp"
            self._mlp = self._fit_mlp(X, yn)
            self._closed = None
        return self

    def predict(self, X: torch.Tensor) -> Optional[torch.Tensor]:
        """Return the predicted rule output, or None when the fitter is abstaining."""
        if self.route is None:
            raise RuntimeError("call fit() first")
        if self.route == "abstain":
            return None
        X = X.float()
        with torch.no_grad():
            if self.route == "closed":
                out = self._closed(X)
            else:
                out = self._mlp(X)
        return out * self._y_std + self._y_mean

    def diagnostics(self) -> dict:
        return {"d": self.d, "n_basis": self.n_basis, "route": self.route,
                "cv_closed": round(self._cv[0], 4), "cv_mlp": round(self._cv[1], 4),
                "abstained": self.route == "abstain",
                "why": ("both methods scored above the abstain threshold"
                        if self.route == "abstain" else
                        "cross-validation picked the lower held-out error")}


if __name__ == "__main__":
    torch.manual_seed(0)
    print("smoke test: fit a quadratic at d=1 and a sinusoid at d=16")
    for d, f, label in ((1, lambda X: (X ** 2).sum(-1, keepdim=True) * 0.5, "quad d=1"),
                        (16, lambda X: torch.sin(3 * X.sum(-1, keepdim=True)), "sin d=16")):
        X = torch.randn(800, d) * 0.5
        y = f(X)
        Xt = torch.randn(300, d) * 0.5
        yt = f(Xt)
        rf = RuleFitter(d=d).fit(X, y)
        pred = rf.predict(Xt)
        rel = float("nan") if pred is None else float(
            (pred - yt).abs().mean() / yt.std())
        print("  %-10s route=%-8s rel_err=%s  %s"
              % (label, rf.route, ("%.4f" % rel) if pred is not None else "abstain",
                 rf.diagnostics()["why"]))
