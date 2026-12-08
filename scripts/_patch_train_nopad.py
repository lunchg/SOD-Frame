"""_patch_train_nopad.py -- stop padding short windows, which taught the model to stop writing.

The failure this fixes, measured at step 11000:

    prose continuation  "巷子很窄…院墙根下" -> "着，的是的，的，的如一般。被了了，，，，，，，，"
    comparison          0.60 -> 0.00

Both probes were asked with a prompt much shorter than T=512, so the model continued into
where the padding had been during training. With 55% of windows being instruction samples of
ten to fifty tokens padded out to 512, most of the gradient was spent describing the padding
region -- and "emit a short string, then commas" is exactly what that teaches.

Two changes:

    1  BATCH BY SOURCE   prose and code windows are full length and are batched as before.
       Instruction windows are trained at their OWN length, never padded, so the model never
       sees a padding region as something to predict.

    2  LOSS MASK         for a short window, only its real tokens are labelled. Combined with
       (1) this means no padding token is ever a target.
"""
import io
import sys

PATH = r"D:\SeaCoT\train_qwen.py"


def main():
    src = io.open(PATH, encoding="utf-8").read()

    old = '''        batch = []
        for _ in range(args.B):
            # the curriculum mixes four sources in every batch: pretrain prose/code, the
            # <ask>/<ans> marker format, Qwen-style reasoning traces, and absent-entity
            # refusals. Mixing rather than staging is deliberate -- n171 measured a single
            # new format for 1500 steps dropping the old capability from 0.9991 to 0.0121.
            text, _tag = curriculum.sample(enc, rng, args.T + 1, int(a * 1e6), int(b * 1e6))
            ids = tok(text, truncation=True, max_length=args.T + 1)["input_ids"]
            if len(ids) < 16:
                batch.append(None)
                continue
            batch.append(ids)
        batch = [x for x in batch if x]
        if not batch:
            continue
        L = args.T
        x = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
        for r, ids in enumerate(batch):
            seg = ids[:L]
            x[r, :len(seg)] = torch.tensor(seg)
        x = x.cuda()
        y = x.clone()
        y[:, :-1] = x[:, 1:]
        y[:, -1] = -100
'''

    new = '''        batch = []
        for _ in range(args.B):
            # four sources mixed in every batch: prose/code (85%), the <ask>/<ans> marker
            # format (6%), reasoning traces (5%), absent-entity refusal (4%).
            text, tag = curriculum.sample(enc, rng, args.T + 1, int(a * 1e6), int(b * 1e6))
            ids = tok(text, truncation=True, max_length=args.T + 1)["input_ids"]
            if len(ids) < 16:
                batch.append(None)
                continue
            # short sources keep their own length: padding them taught the model that the
            # padding region is something to continue, which is how "，，，，" appeared
            if curriculum.is_short_source(tag):
                ids = ids[:min(len(ids), args.T)]
            batch.append(ids)
        batch = [x for x in batch if x]
        if not batch:
            continue
        # batch length = the longest window in THIS batch, never a fixed T. With a mixed
        # batch that means full-length prose sets the length and short windows are masked,
        # not padded.
        L = max(len(ids) for ids in batch)
        x = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.bool)
        for r, ids in enumerate(batch):
            seg = ids[:L]
            x[r, :len(seg)] = torch.tensor(seg)
            mask[r, :len(seg)] = True
        x = x.cuda()
        y = x.clone()
        y[:, :-1] = x[:, 1:]
        y[:, -1] = -100
        # no padding token may ever be a label
        y[~mask.cuda()] = -100
'''

    if old not in src:
        print("PATTERN NOT FOUND -- file unchanged")
        return 1
    src = src.replace(old, new, 1)
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    print("train_qwen.py patched: short windows are no longer padded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
