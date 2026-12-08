"""_patch_ema.py -- make the readout EMA a once-per-step operation instead of a side effect.

S6 from the model audit: `readout()` updates `r_mean_ema` whenever `self.training` is true.
With grad_checkpoint enabled, backward RECOMPUTES the forward, so the EMA is updated twice
per step. Measured by the auditor: ||ema|| went 2.6156e-02 after forward to 5.2050e-02 after
backward, and two calls of `readout()` on the same input gave R values differing by 2.35e-4.

Two consequences, both bad:

  1  the gradient is computed against a DIFFERENT EMA than the forward used, so the
     centring term is inconsistent between the two passes;
  2  the project's standard diagnostic -- "run the same input twice and compare the
     outputs" -- reports a non-zero difference that is instrument noise, not model
     behaviour. That is the same class of false signal as the autocast equivalence failure
     in n138.

The fix moves the update out of the forward. `readout()` only READS the EMA; a new
`update_readout_ema()` is called explicitly once per optimiser step from the training loop.
Anything that does not call it (all the eval and probe scripts) now gets a forward with no
hidden state change, which is what they assume.
"""
import io
import sys

PATH = r"D:\SeaCoT\scripts\sod_layer.py"

OLD = '''        if self.training:
            with torch.no_grad():
                d = float(getattr(self, "r_ema_decay", 0.99))
                self.r_mean_ema.mul_(d).add_((1.0 - d) * Rm.detach().mean(dim=(0, 1)))'''

NEW = '''        # S6: the EMA used to be updated HERE, inside the forward. With grad_checkpoint the
        # backward recomputes the forward, so it was updated twice per step and the gradient
        # saw a different centring term than the forward used. It also made "same input
        # twice" non-reproducible, which is this project's main diagnostic. The update is
        # now explicit: callers that train must call update_readout_ema() once per step.
        if self.training:
            self._last_Rm_mean = Rm.detach().mean(dim=(0, 1))
        '''

OLD2 = '''    def forward(self, H):'''

NEW2 = '''    def update_readout_ema(self):
        """fold the most recent readout into the running mean. Call once per step."""
        v = getattr(self, "_last_Rm_mean", None)
        if v is None:
            return
        with torch.no_grad():
            d = float(getattr(self, "r_ema_decay", 0.99))
            self.r_mean_ema.mul_(d).add_((1.0 - d) * v)

    def forward(self, H):'''


def main():
    src = io.open(PATH, encoding="utf-8").read()
    if OLD not in src:
        print("PATTERN 1 NOT FOUND")
        return 1
    src = src.replace(OLD, NEW, 1)
    if OLD2 not in src:
        print("PATTERN 2 NOT FOUND")
        return 1
    # insert the new method just before SeaCell.forward, which follows readout()
    src = src.replace(OLD2, NEW2, 1)
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    print("EMA update moved out of the forward")
    return 0


if __name__ == "__main__":
    sys.exit(main())
