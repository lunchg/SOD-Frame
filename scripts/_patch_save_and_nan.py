"""_patch_save_and_nan.py -- two safety changes for the 17-day run.

F5  NaN GUARD
    clip_grad_norm_ does not protect against a non-finite gradient: it scales by
    total/(total+eps), and NaN*total is still NaN, so one bf16 overflow writes NaN into every
    weight and every later loss is NaN. The checkpoint overwrites every 1000 steps, so the
    final .pt would contain NaN and 17 days would be lost. The fix is to detect the
    non-finite loss, skip the step, and abort after repeated occurrences.

F4  run_config in the checkpoint
    save() must record qa_ratio / T / B / train_mb / holdout so --resume can refuse to
    continue with different ones. Without it the comparison has nothing to compare.
"""
import io
import sys

PATH = r"D:\SeaCoT\train_seacot.py"

# ---------- 1. the save() function gains run_config and meta is written alongside ----------
OLD_SAVE = '''    def save(step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "steps": step, "losses": losses[-5000:], "cfg": vars(cfg),
                    "vocab": V, "T": args.T, "B": args.B, "lr": args.lr,
                    "train_mb": args.train_mb}, args.out)'''

NEW_SAVE = '''    def save(step):
        # F4: run_config travels with the checkpoint so --resume can refuse a changed
        # qa_ratio / holdout / T instead of silently training something else for days.
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "steps": step, "losses": losses[-5000:], "cfg": vars(cfg),
                    "vocab": V, "T": args.T, "B": args.B, "lr": args.lr,
                    "train_mb": args.train_mb,
                    "run_config": {"qa_ratio": args.qa_ratio, "T": args.T, "B": args.B,
                                   "train_mb": args.train_mb, "holdout": args.holdout}},
                   args.out)
        # M2: write the meta next to the .pt, in the same call, so a killed run does not
        # leave a fresh checkpoint with a stale meta from the previous session.
        try:
            json.dump({"steps": step, "T": args.T, "B": args.B, "lr": args.lr,
                       "bf16": bool(args.bf16), "qa_ratio": args.qa_ratio,
                       "train_mb": args.train_mb, "holdout": args.holdout,
                       "train_loss_recent": (round(sum(losses[-100:]) / len(losses[-100:]), 4)
                                             if losses else None),
                       "ckpt": args.out},
                      io.open(args.out.replace(".pt", "_meta.json"), "w", encoding="utf-8"),
                      indent=1, ensure_ascii=False)
        except Exception:
            pass'''

# ---------- 2. the train step gains a NaN guard ----------
OLD_STEP = '''        with ctx:
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        losses.append(float(loss.detach()))'''

NEW_STEP = '''        with ctx:
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        if not torch.isfinite(loss):
            # F5: skip the step. clip_grad_norm_ cannot rescue a non-finite gradient --
            # it scales by total/(total+eps) and NaN survives. Without this the first bf16
            # overflow poisons every weight and the checkpoint overwrites with NaN.
            nan_skips += 1
            say("   [skip] non-finite loss at step %d (%d so far)" % (step, nan_skips))
            opt.zero_grad()
            if nan_skips >= 20:
                raise SystemExit("20 non-finite losses; stopping rather than writing NaN "
                                 "into the checkpoint")
            continue
        opt.zero_grad()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                     error_if_nonfinite=False))
        opt.step()
        losses.append(float(loss.detach()))'''

OLD_STATE = '''    ce = torch.nn.CrossEntropyLoss()
    model.train()
    t0 = time.time()
    last_eval = None'''

NEW_STATE = '''    ce = torch.nn.CrossEntropyLoss()
    model.train()
    t0 = time.time()
    last_eval = None
    nan_skips = 0'''


def patch(src, old, new, label):
    if old not in src:
        print("  PATTERN NOT FOUND: %s" % label)
        return src, False
    return src.replace(old, new, 1), True


def main():
    src = io.open(PATH, encoding="utf-8").read()
    ok = True
    src, a = patch(src, OLD_SAVE, NEW_SAVE, "save()")
    ok &= a
    src, b = patch(src, OLD_STEP, NEW_STEP, "train step")
    ok &= b
    src, c = patch(src, OLD_STATE, NEW_STATE, "state init")
    ok &= c
    if not ok:
        print("NOT ALL PATTERNS MATCHED -- file unchanged")
        return 1
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    print("patched: save() + NaN guard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
