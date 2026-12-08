"""curriculum.py -- the four data sources for the long run, and how they are mixed.

MEASURED FAILURE OF THE FIRST MIX (0.45 pretrain / 0.25 marker / 0.20 trace / 0.10 refuse,
11000 steps, 6 hours):

    prose continuation   collapsed to "着，的是的，的，的如一般。被了了，，，，，，，，"
    marker copy          0.00   (the target; 25% of the budget was spent on it)
    reasoning trace      0.25   (output was "1\t这个的是\n像是了\t了像是，，，，")
    refusal              1.00   but fake -- it answered 我不 to everything
    comparison           0.60 -> 0.00 regression

The cause was the ratio, not the model. 55% of windows were short instruction samples of a
few dozen tokens, padded out to T=512, so most of the gradient described one thing: "emit a
short string, then fill the rest". That is a stopping habit, and it overwrote the language.
Loss fell to 1.55 because this is easy to fit, and the loss curve looked healthy the whole
time -- which is exactly why the curve is not the report.

The fix has two parts:

    1  prose must dominate, because prose is what keeps the language intact
    2  short sources must not pad the batch; see `sample()` and the T handling in
       train_qwen.py, which now skips padding for short windows.

Added after the failure: `is_short_source(tag)` so the trainer can tell which windows are
full length. A short window that gets padded teaches the model where to stop writing.
"""
from __future__ import annotations

import io
import os
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(ROOT, "data", "corpus", "_work", "train.txt")
CODE = os.path.join(ROOT, "data", "corpus", "github_python_decoded_v2.txt")

# Prose/code dominant. The instruction sources are seasoning, not a third of the diet.
MIX = {
    "pretrain": 0.85,
    "marker": 0.06,
    "trace": 0.05,
    "refuse": 0.04,
}


def is_short_source(tag):
    """True for windows that are naturally much shorter than T.

    Every probe that failed in the first run came from these. They are still trained on, but
    the trainer must not pad them to T -- otherwise the padding itself is most of what the
    model sees for that source.
    """
    return tag in ("marker", "trace", "refuse")


def load_bytes(path, nbytes, rng, lo=0, hi=None):
    nbytes, lo = int(nbytes), int(lo)
    size = os.path.getsize(path)
    hi = size if hi is None else min(int(hi), size)
    span = max(1, hi - lo - nbytes)
    off = lo + rng.randrange(span)
    with io.open(path, "rb") as fh:
        fh.seek(off)
        raw = fh.read(nbytes)
    # both ends may cut a UTF-8 sequence; ignoring the partial bytes keeps the read
    # acceptance rate at 100% (rejecting whole reads instead dropped 64% -- n179)
    return raw.decode("utf-8", errors="ignore")


def marker_window(enc, rng, chars):
    """the <ask>/<ans> format the project's own model was trained on."""
    import mixed_corpus as mc
    name = rng.choice(mc.NAMES) + str(rng.randint(10, 9999))
    place = rng.choice(mc.PLACES)
    num = "%04d" % rng.randint(1000, 9999)
    field = rng.choice(mc.FIELD_TEMPLATES)
    ask = rng.choice(mc.ASK_TEMPLATES)
    head = field.format(n=name, p=place, v=num)
    return "%s<ask>%s<ans>%s。%s" % (head, ask.format(n=name), num,
                                     rng.choice(mc.CONT_TAIL))[:chars]


def trace_window(enc, rng, chars):
    """a two-step reasoning trace, with the wording varied.

    n160 measured that one fixed phrasing lets the model key on that phrasing rather than on
    the arithmetic (a digit shape never seen in training produced 9000 -> 4000).
    """
    a, b = rng.randint(1, 9), rng.randint(1, 9)
    c = a + b
    forms = [
        "问：%d加%d等于多少？\n先算个位：%d 加 %d 得 %d。答案：%d。" % (a, b, a, b, c, c),
        "问：%d+%d=？\n第一步，%d 和 %d 相加。第二步，得到 %d。所以答案是 %d。"
        % (a, b, a, b, c, c),
        "%d加%d，先想 %d，再加 %d，得 %d。因此答 %d。" % (a, b, a, b, c, c),
    ]
    txt = rng.choice(forms)
    if rng.random() < 0.35:
        x, y = sorted((rng.randint(1, 9), rng.randint(1, 9)), reverse=True)
        d = x - y
        txt = "问：%d减%d=？\n从 %d 里去掉 %d，剩 %d。答案：%d。" % (x, y, x, y, d, d)
    return txt[:chars]


def refuse_window(enc, rng, chars):
    import mixed_corpus as mc
    fake = rng.choice(mc.NAMES) + str(rng.randint(10000, 99999))
    forms = [
        "<ask>请问%s住在哪里，门牌号是<ans>%s" % (fake, mc.REFUSE),
        "问题：%s的门牌号是多少？\n资料里没有这个人的记录，所以%s。" % (fake, mc.REFUSE),
        "查%s的住址：资料中没有找到，%s。" % (fake, mc.REFUSE),
    ]
    return rng.choice(forms)[:chars]


def sample(enc, rng, chars, train_lo, train_hi):
    """one training window: (text, tag)."""
    r = rng.random()
    if r < MIX["pretrain"]:
        if rng.random() < 0.8:
            return load_bytes(CORPUS, int(chars * 3), rng, lo=train_lo, hi=train_hi), "pretrain"
        return load_bytes(CODE, int(chars * 2), rng, lo=0, hi=300_000_000), "pretrain"
    r -= MIX["pretrain"]
    if r < MIX["marker"]:
        return marker_window(enc, rng, chars), "marker"
    r -= MIX["marker"]
    if r < MIX["trace"]:
        return trace_window(enc, rng, chars), "trace"
    return refuse_window(enc, rng, chars), "refuse"


def check_mix(enc, n=4000, seed=0):
    """sample and report the realised fractions -- an unmeasured mix is a wish."""
    rng = random.Random(seed)
    counts = {}
    for _ in range(n):
        _, tag = sample(enc, rng, 512, 0, 600_000_000)
        counts[tag] = counts.get(tag, 0) + 1
    return {k: round(v / n, 4) for k, v in counts.items()}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    enc = oc_enc.OCEncoder()
    print("declared:", MIX)
    print("measured:", check_mix(enc))
    rng = random.Random(1)
    seen = {}
    for _ in range(3000):
        txt, tag = sample(enc, rng, 512, 0, 600_000_000)
        if tag not in seen:
            seen[tag] = txt
        if len(seen) == 4:
            break
    for tag in ("pretrain", "marker", "trace", "refuse"):
        print("\n[%s] short=%s %r" % (tag, is_short_source(tag), seen.get(tag, "")[:110]))
