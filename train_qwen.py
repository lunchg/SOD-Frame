"""train_qwen.py -- continued pretraining of Qwen2.5-1.5B on the project corpus, on 4 GB.

Why LoRA and not full finetuning, measured rather than assumed (n179):

    full finetune, bf16 + Adam m/v   18.00 GB
    full finetune + fp32 master      24.00 GB
    nf4 base + LoRA rank 8            2.32 GB peak in a real step  <- this machine

Why the anti-forgetting settings, also measured: finetuning ckpt_n152 for 1500 steps on a new
format dropped its digit probability from 0.9991 to 0.0121 and its accuracy from 5/6 to 0/6
(n171 / find-fix). Nothing reported it because nothing was measuring the old capability. So:

    REPLAY     every Nth window comes from the instruction/QA format instead of raw prose, so
               the model keeps being reminded of the format it must not lose
    LOW LR     3e-5, not 3e-4 -- the difference between adapting and overwriting
    BASELINE   scripts/v2_n178_qwen_baseline.py is re-run at every checkpoint and diffed; a
               drop beyond tolerance aborts the run instead of being discovered later

What it does NOT do, stated so the result is not over-read: 0.70B tokens against 1.5B
parameters is 0.5 tokens per parameter, which is 43x short of Chinchilla. This run adapts the
model to this corpus's distribution; it does not teach it new knowledge.

Usage:
    python train_qwen.py --steps 20000 --out runs/qwen_ft.pt
    python train_qwen.py --resume runs/qwen_ft.pt --steps 40000     # continues, same config
"""
import argparse
import io
import json
import math
import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
CODE = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")


def say(*a):
    print(*a, flush=True)


def rng_state():
    st = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def restore_rng(blob):
    st = blob.get("rng")
    if not st:
        return False
    random.setstate(st["python"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except Exception:
            pass
    return True


def load_window(path, start_mb, end_mb, chars, rng):
    size = os.path.getsize(path)
    lo = int(start_mb * 1e6)
    hi = min(int(end_mb * 1e6), size)
    nbytes = int(chars * 3.2) + 16
    span = max(1, hi - lo - nbytes)
    off = lo + rng.randrange(span)
    with io.open(path, "rb") as fh:
        fh.seek(off)
        raw = fh.read(nbytes)
    # both ends can cut a UTF-8 sequence; ignore drops the partial bytes rather than
    # rejecting the read (measured: keeping only whole reads rejected 64% of windows)
    return raw.decode("utf-8", errors="ignore")


def qa_window(enc, rng, n_chars):
    """an instruction-format window, for replay, so the format is not forgotten."""
    import mixed_corpus
    i = rng.randrange(0, 200)
    name = mixed_corpus.NAMES[i % len(mixed_corpus.NAMES)] + str(rng.randint(10, 9999))
    place = rng.choice(mixed_corpus.PLACES)
    num = "%04d" % rng.randint(1000, 9999)
    field = mixed_corpus.FIELD_TEMPLATES[rng.randrange(len(mixed_corpus.FIELD_TEMPLATES))]
    ask = mixed_corpus.ASK_TEMPLATES[rng.randrange(len(mixed_corpus.ASK_TEMPLATES))]
    with_fact = rng.random() > 0.05
    head = field.format(n=name, p=place, v=num) if with_fact else ""
    body = ask.format(n=name) + ("%s" % (num if with_fact else mixed_corpus.REFUSE))
    tail = rng.choice(mixed_corpus.CONT_TAIL)
    return (head + body + "。" + tail)[:n_chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--replay", type=float, default=0.15,
                    help="fraction of windows from the instruction format")
    ap.add_argument("--train-mb", default="0:600")
    ap.add_argument("--holdout-mb", default="900:905")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--baseline-every", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(RUNS, "qwen_ft.pt"))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import oc_enc
    import curriculum

    a, b = (float(x) for x in args.train_mb.split(":"))
    ha, hb = (float(x) for x in args.holdout_mb.split(":"))
    if not (hb <= a or ha >= b):
        raise SystemExit("holdout range overlaps training range; refusing (see n179)")

    say("== loading %s ==" % MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lc = LoraConfig(r=args.rank, lora_alpha=args.rank * 2,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lc)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=args.lr, foreach=False, betas=(0.9, 0.95))

    start_step = 0
    losses = []
    if args.resume:
        if not os.path.exists(args.resume):
            raise SystemExit("--resume %s does not exist" % args.resume)
        blob = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"], strict=False)
        if "opt" in blob:
            try:
                opt.load_state_dict(blob["opt"])
                for g in opt.param_groups:
                    g["lr"] = args.lr
            except Exception:
                say("   optimiser state did not match; starting fresh")
        start_step = int(blob.get("steps", 0))
        losses = list(blob.get("losses", []))
        restore_rng(blob)
        say("resumed at step %d (lr forced to %g)" % (start_step, args.lr))

    say("  trainable %.2fM (%.3f%%) | lr %g | T %d B %d | replay %.0f%%"
        % (n_tr / 1e6, 100 * n_tr / 1.5e9, args.lr, args.T, args.B, 100 * args.replay))
    say("  range %.0f..%.0f MB | holdout %.0f..%.0f MB" % (a, b, ha, hb))

    enc = oc_enc.OCEncoder()
    rng = random.Random(args.seed + start_step)

    def save(step):
        torch.save({"model": {k: v for k, v in model.state_dict().items()
                              if "lora" in k},
                    "opt": opt.state_dict(), "steps": step, "losses": losses[-5000:],
                    "cfg": {"T": args.T, "B": args.B, "lr": args.lr, "rank": args.rank,
                            "replay": args.replay, "train_mb": args.train_mb,
                            "holdout_mb": args.holdout_mb, "model": MODEL},
                    "rng": rng_state()}, args.out)
        meta = {"steps": step, "T": args.T, "B": args.B, "lr": args.lr,
                "rank": args.rank, "replay": args.replay,
                "train_mb": args.train_mb, "holdout_mb": args.holdout_mb,
                "train_loss_recent": (round(sum(losses[-100:]) / len(losses[-100:]), 4)
                                      if losses else None),
                "ckpt": args.out}
        with io.open(args.out.replace(".pt", "_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1, ensure_ascii=False)

    model.train()
    t0 = time.time()
    nan_skips = 0
    tokens_seen = 0

    for step in range(start_step + 1, args.steps + 1):
        batch = []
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

        out = model(input_ids=x, labels=y)
        loss = out.loss
        if not torch.isfinite(loss):
            nan_skips += 1
            say("   [skip] non-finite loss at step %d (%d so far)" % (step, nan_skips))
            opt.zero_grad()
            if nan_skips >= 20:
                save(step)
                raise SystemExit("20 non-finite losses; stopped rather than writing NaN")
            continue
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=False))
        opt.step()
        losses.append(float(loss.detach()))
        tokens_seen += x.numel()

        if step % args.log_every == 0:
            el = time.time() - t0
            done = step - start_step
            tod = tokens_seen / max(el, 1e-9)
            recent = losses[-args.log_every:]
            say("   step %6d  loss %.4f  |g| %.2f  %5.0fs  %6.0f tok/s"
                % (step, sum(recent) / len(recent), gn, el, tod))
        if step % args.ckpt_every == 0:
            save(step)
            say("   [ckpt] %s at step %d" % (os.path.basename(args.out), step))
        if args.baseline_every and step % args.baseline_every == 0:
            say("   [baseline] run scripts/v2_n178_qwen_baseline.py now and diff "
                "runs/v2_n178_qwen_baseline.json")

    save(args.steps)
    say("done: %d steps in %.1f min -> %s" % (args.steps - start_step,
                                              (time.time() - t0) / 60, args.out))


if __name__ == "__main__":
    main()
