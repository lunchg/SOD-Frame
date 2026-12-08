"""_patch_resume.py -- replace the resume block in train_seacot.py with a safe version.

Written as a script rather than a manual edit because the block is 20 lines and must match
exactly; this way the replacement is verifiable and the failure mode is "pattern not found"
rather than a silently mis-edited file.
"""
import io
import os
import sys

PATH = r"D:\SeaCoT\train_seacot.py"

OLD = '''    if args.resume and os.path.exists(args.resume):
        blob = torch.load(args.resume, map_location="cuda", weights_only=False)
        sd = blob["model"]
        # A checkpoint built before the instruction markers has 2 fewer embedding rows.
        # strict=False keeps the old weights exactly where they were and leaves the two new
        # rows at their init, which is correct: ids 8621/8622 never appeared in that
        # checkpoint's training, so there is no weight to restore for them.
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            say("resumed with %d missing / %d unexpected tensors (vocabulary grew?)"
                % (len(missing), len(unexpected)))
            for k in list(missing)[:3]:
                say("   missing: %s" % k)
        if "opt" in blob:
            try:
                opt.load_state_dict(blob["opt"])
            except (ValueError, RuntimeError):
                say("   optimiser state did not match, starting it fresh")
        start_step = int(blob.get("steps", 0))
        losses = list(blob.get("losses", []))
        say("resumed from %s at step %d" % (os.path.basename(args.resume), start_step))
'''

NEW = '''    if args.resume:
        # S3: a typo in --resume used to start a fresh run SILENTLY and then overwrite the
        # only good checkpoint 1000 steps later. Refuse instead.
        if not os.path.exists(args.resume):
            raise SystemExit("--resume %s does not exist; refusing to start from scratch "
                             "and overwrite the output" % args.resume)
        blob = torch.load(args.resume, map_location="cuda", weights_only=False)
        sd = blob["model"]

        # F4 / M3: the run configuration must match. A changed --qa-ratio or a changed
        # --holdout silently changes what the remaining days train on, and no code would
        # notice: run 3 days at qa-ratio 0.5, restart without the flag, and the next 14 days
        # are pure prose with a pretty loss curve.
        saved = blob.get("run_config", {})
        now = {"qa_ratio": args.qa_ratio, "T": args.T, "B": args.B,
               "train_mb": args.train_mb, "holdout": args.holdout}
        mismatched = {k: (saved.get(k), now[k]) for k in now
                      if k in saved and saved[k] != now[k]}
        if mismatched:
            say("resume config differs from the checkpoint:")
            for k, (was, is_now) in mismatched.items():
                say("   %-10s was %r -> now %r" % (k, was, is_now))
            raise SystemExit("refusing to resume with a different run_config; pass matching "
                             "arguments, or train to a new --out")

        # S1: strict=False does NOT tolerate a shape mismatch, so a checkpoint from before
        # the <ask>/<ans> markers (8621 embedding rows) raised "size mismatch" here and the
        # comment claiming strict=False handled it was wrong. Copy the rows that exist and
        # leave the new ones at their init -- ids 8621/8622 were never trained in it.
        cur = model.state_dict()
        migrated = []
        for k, v in list(sd.items()):
            if k not in cur:
                continue
            if cur[k].shape == v.shape:
                cur[k] = v
            elif v.dim() == 2 and cur[k].dim() == 2 and cur[k].shape[1] == v.shape[1]:
                merged = cur[k].clone()
                n = min(cur[k].shape[0], v.shape[0])
                merged[:n] = v[:n]
                cur[k] = merged
                migrated.append((k, v.shape[0], cur[k].shape[0]))
        missing, unexpected = model.load_state_dict(cur, strict=False)
        for k, old_n, new_n in migrated:
            say("   %s: kept %d of %d rows (vocabulary grew)" % (k, old_n, new_n))
        if missing or unexpected:
            say("   %d missing / %d unexpected tensors after migration"
                % (len(missing), len(unexpected)))

        if "opt" in blob:
            try:
                opt.load_state_dict(blob["opt"])
                # S2: load_state_dict overwrites param_groups INCLUDING lr, so an --lr given
                # on resume was silently ignored and the run kept the old rate.
                for g in opt.param_groups:
                    g["lr"] = args.lr
                say("   optimiser restored; lr forced to %g from --lr" % args.lr)
            except (ValueError, RuntimeError) as e:
                say("   optimiser state did not match (%s), starting it fresh"
                    % type(e).__name__)
        start_step = int(blob.get("steps", 0))
        losses = list(blob.get("losses", []))
        say("resumed from %s at step %d" % (os.path.basename(args.resume), start_step))
'''


def main():
    src = io.open(PATH, encoding="utf-8").read()
    if OLD not in src:
        print("PATTERN NOT FOUND -- file unchanged")
        return 1
    src = src.replace(OLD, NEW, 1)
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    print("resume block replaced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
