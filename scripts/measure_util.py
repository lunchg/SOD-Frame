# -*- coding: utf-8 -*-
"""measure_util.py -- the shared instrument for the n151 / n153 / n155 re-measurements.

Why a shared module. The three scripts are measuring the same model with the same
prompt-building rules, and the audit found that n153 and n155 disagreed (COPY 0.833 vs
1.000) on a prompt that is byte-identical. A disagreement like that cannot be fixed in one
script at a time, because the fix is a property of the instrument, not of the question:
determinism, token-id scoring, repeated runs, and confidence intervals must be identical
everywhere or the numbers are not comparable.

What this module fixes, and why each piece is needed:

    pin()            make_deterministic() + seed_everything(0) before the model is built.
                     Nothing else matters if the arithmetic is not pinned: bf16 reduction
                     order flips argmax on near-ties and every threshold in this project
                     (0.8, 0.95, 0.05) fits inside one flip.
    build_model()    the n151 script had vocabulary-row merging logic (8621 -> 8623) that
                     n153/n155 lacked, so they would silently drop the two marker rows.
                     One implementation, one report of what was merged.
    gen_ids()        delegates to determinism.generate_ids so scoring never touches decoded
                     text. OCEncoder.decode DROPS <unk>, which shifts the answer window: a
                     model emitting [unk,'1','0','0','0'] decodes to "1000" and scores as a
                     correct answer it never produced. state_in generation is the one case
                     determinism.generate_ids cannot express, so it is mirrored here.
    score()          score_by_ids on ids, never on strings.
    UnkMeter         reports the <unk> rate of prompt and generation, because a high unk
                     rate means the measurement is of the encoder, not of the model.
    repeat()         every measurement is run >=3 times; min/median/max are reported.
                     A non-zero spread is itself the finding.
    ci()             Wilson 95% interval, so n=12 is never reported as if 1.000 were exact.
    OOD groups       test data that is NOT the training distribution: unseen names, unseen
                     sentence frames, unseen number range. Known-name and new-name results
                     are reported separately, because "learned the ability" and "memorised
                     the template" produce the same single accuracy number.

Nothing in this module knows about n151, n153 or n155. It is only instrument.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import determinism as D                                   # noqa: E402


# ------------------------------------------------------------------ logging
class Log(object):
    """print + append to a UTF-8 log file. The Windows console mangles CJK, the file does
    not, so the run is read back from the file rather than trusted from the terminal."""

    def __init__(self, path):
        self.path = path
        self.buf = io.open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        self.buf.write(line + "\n")
        self.buf.flush()

    def close(self):
        try:
            self.buf.close()
        except Exception:
            pass


# ------------------------------------------------------------------ determinism
def pin(log=None):
    """call FIRST, before any model is constructed."""
    st = D.make_deterministic(warn_only=True)
    D.seed_everything(0)
    if log is not None:
        log("determinism: %s" % json.dumps(st))
        log("seed: 0 (random/numpy/torch/cuda), torch %s" % torch.__version__)
    return st


# ------------------------------------------------------------------ model
def build_model(enc, ckpt, log=None):
    """the one loader. Handles the vocabulary growth that n151 had special-cased."""
    import sod_layer as SL
    from sod_v1_config import SODConfig

    D.seed_everything(0)                     # before construction: init must be reproducible
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    m = SL.SODModel(cfg).cuda().eval()

    report = {"ckpt": os.path.basename(ckpt) if ckpt else None}
    if ckpt and os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location="cuda", weights_only=False)
        sd = blob.get("model", blob)
        cur = m.state_dict()
        merged, kept, skipped = [], 0, []
        for k, v in sd.items():
            if k not in cur:
                skipped.append(k)
                continue
            if cur[k].shape == v.shape:
                cur[k] = v
                kept += 1
            elif v.dim() == 2 and cur[k].dim() == 2 and cur[k].shape[1] == v.shape[1]:
                n = min(cur[k].shape[0], v.shape[0])
                cur[k][:n] = v[:n]
                merged.append((k, n, cur[k].shape[0]))
                kept += 1
            else:
                skipped.append("%s shape %s vs %s" % (k, tuple(v.shape), tuple(cur[k].shape)))
        m.load_state_dict(cur, strict=False)
        report.update({"steps": blob.get("steps", -1), "tensors_loaded": kept,
                       "merged_for_vocab": merged, "skipped": skipped[:6]})
        if log is not None:
            log("   loaded %s steps=%s tensors=%d"
                % (report["ckpt"], report["steps"], kept))
            for k, n, tot in merged:
                log("   vocab grew: %s kept %d of %d rows" % (k, n, tot))
    else:
        if log is not None:
            log("   NO CHECKPOINT -- this is an untrained init, results are not the model")
    report["vocab_size"] = len(enc)
    return m, report


# ------------------------------------------------------------------ generation
@torch.no_grad()
def gen_ids(model, prompt_ids, n_gen=8, state=None, window=1024):
    """greedy generation returning TOKEN IDS.

    With state=None this is determinism.generate_ids verbatim. With state given it mirrors
    that loop and threads state_in, which the helper cannot express. Decoding happens only
    for display; every score below is computed on ids.
    """
    if state is None:
        return D.generate_ids(model, prompt_ids, n_gen)
    cur = list(prompt_ids)
    out = []
    st = state
    for _ in range(n_gen):
        x = torch.tensor([cur[-window:]], device="cuda")
        lg, st = model(x, None, state_in=st, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        cur.append(nxt)
    return out


@torch.no_grad()
def state_of(model, ids, T=256):
    """encode a passage into the seahorse state. None entries are preserved, not dropped:
    n153's version filtered `[t for t in st if t is not None]`, which silently shifts layer
    indices if any layer ever returns None -- the state would then be spliced into the wrong
    layer and the arm would measure a shape mismatch instead of the state."""
    st = None
    for s in range(0, len(ids), T):
        ch = ids[s:s + T]
        if len(ch) < 4:
            break
        x = torch.tensor([ch], device="cuda")
        _, st = model(x, None, state_in=st, return_state=True)
    return None if st is None else [t.detach() if torch.is_tensor(t) else t for t in st]


def state_bytes(st):
    """true stored size of a state, in bytes."""
    if st is None:
        return 0
    return sum(int(t.numel() * t.element_size()) for t in st if torch.is_tensor(t))


def state_bytes_int4(st):
    """4 bits per element, the n128 result (state cosine 0.9976 at 4x)."""
    if st is None:
        return 0
    return sum(int(t.numel() * 0.5) for t in st if torch.is_tensor(t))


def zeros_like_state(st):
    return [torch.zeros_like(t) if torch.is_tensor(t) else t for t in st]


# ------------------------------------------------------------------ scoring
class UnkMeter(object):
    """counts <unk> in prompts and generations. Printed on every run: if the prompts carry
    unk the measurement is of the encoder, and if generations carry unk the decoded text
    understates the error (decode drops unk)."""

    def __init__(self, enc):
        self.enc = enc
        self.p_tok = self.p_unk = self.g_tok = self.g_unk = 0

    def prompt(self, ids):
        self.p_tok += len(ids)
        self.p_unk += sum(1 for i in ids if i == self.enc.unk)

    def gen(self, ids):
        self.g_tok += len(ids)
        self.g_unk += sum(1 for i in ids if i == self.enc.unk)

    def report(self):
        return {"prompt_tokens": self.p_tok, "prompt_unk": self.p_unk,
                "prompt_unk_rate": round(self.p_unk / max(1, self.p_tok), 4),
                "gen_tokens": self.g_tok, "gen_unk": self.g_unk,
                "gen_unk_rate": round(self.g_unk / max(1, self.g_tok), 4)}


def score(gen, target):
    """exact-prefix match on IDS. see determinism.score_by_ids."""
    return D.score_by_ids(gen, target)


def digits_span(ids, enc):
    """the first run of >=4 generated ids that decode to digits."""
    s = ""
    for i in ids:
        ch = enc.tokens[i] if 0 <= i < len(enc.tokens) else ""
        if len(ch) == 1 and ch.isdigit():
            s += ch
        else:
            break
    return s


# ------------------------------------------------------------------ statistics
def repeat(fn, times=3):
    """run a measurement >=3 times. Returns the per-run results so a caller can both
    summarise min/median/max AND show that the values are identical (determinism)."""
    return [fn() for _ in range(times)]


def spread(values):
    vals = list(values)
    return {"values": vals, "min": min(vals), "max": max(vals),
            "median": sorted(vals)[len(vals) // 2],
            "spread": max(vals) - min(vals),
            "reproducible": (max(vals) - min(vals)) == 0}


def ci(k, n):
    """Wilson 95% interval."""
    return D.wilson(k, n)


def fmt_ci(k, n):
    lo, hi = D.wilson(k, n)
    return "%d/%d = %.3f [%.3f, %.3f]" % (k, n, k / n if n else 0.0, lo, hi)


def rate_block(per_run, metrics):
    """per_run: list of dicts {metric: (ok, total)}. Returns {metric: {rate, ci, spread}}."""
    out = {}
    for mt in metrics:
        rates = [v[mt][0] / v[mt][1] if v[mt][1] else 0.0 for v in per_run]
        ks = [v[mt][0] for v in per_run]
        ns = [v[mt][1] for v in per_run]
        lo, hi = ci(int(round(sum(ks) / len(ks))), ns[0])
        mean_k = sum(ks) / len(ks)
        out[mt] = {"k": ks, "n": ns, "rate": round(sum(rates) / len(rates), 4),
                   "ci95": [round(lo, 4), round(hi, 4)],
                   "min": round(min(rates), 4), "median": round(sorted(rates)[len(rates) // 2], 4),
                   "max": round(max(rates), 4),
                   "spread": round(max(rates) - min(rates), 6),
                   "reproducible": (max(rates) - min(rates)) == 0,
                   "mean_k": mean_k}
    return out


# ------------------------------------------------------------------ test data
# The 12 names the ORIGINAL n151/n153/n155 used. They are the first 12 entries of
# mixed_corpus.NAMES, i.e. they are IN the training distribution, and the original scripts
# tested only these -- which cannot separate "learned the ability" from "memorised these 12".
KNOWN_NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师",
               "贲主任", "逄老板", "郗教授", "隗师傅", "眭主管", "蒯律师"]

# NEW names: none of these appear in mixed_corpus.NAMES, and none of their surnames do
# either (褚 缪 滕 盛 樊 骆 霍 桂). Checked against the vocab: zero <unk>.
NEW_NAMES = ["褚监理", "缪技师", "滕专员", "盛科员", "樊干事", "骆巡检", "霍调度", "桂文书"]

TRAIN_PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区"]
NEW_PLACES = ["城东的旧邮局宿舍", "湖边的水产公司家属楼", "后街的印刷厂平房",
              "东关的供销社小院"]

# training frames, kept for the in-distribution control arm
TRAIN_FIELD = "{n}住在{p}，门牌号是{v}。"
TRAIN_ASK = "<ask>请问{n}住在哪里，门牌号是<ans>"

# NEW frames: different field syntax and a question that does not end in the training
# suffix "门牌号是". Both are unseen word orders, not unseen words.
NEW_FIELD = [
    "{n}的住处登记在{p}，门牌号记作{v}。",
    "住户名册上有{n}，地址是{p}，门牌号一栏写着{v}。",
    "{n}报的住址是{p}，门牌号填的是{v}。",
]
NEW_ASK = [
    "<ask>想查{n}的住址，门牌号是多少<ans>",
    "<ask>问一下{n}住哪条街，门牌号是<ans>",
    "<ask>{n}家门牌号多少，门牌号是<ans>",
]

REFUSE = "这个我不清楚"


def num4(i, base=1000, span=8000):
    """training produced "%04d" % randrange(1000, 9000), so 1000-8999 is in-distribution."""
    return "%04d" % (base + (i * 733) % span)


def ood_number(i):
    """9000-9999: the training range ends at 8999, so these four-digit values never
    occurred. Still 4 digits, so the answer SHAPE is unchanged -- only the values are new."""
    return "%04d" % (9000 + (i * 317) % 1000)


GROUPS = {
    "A": "known name + TRAINING frame + training number   (in-distribution control)",
    "B": "known name + NEW frame      + new number         (frame+range shift)",
    "C": "NEW name   + NEW frame      + new number         (name+frame+range shift)",
    "D": "NEW name   + TRAINING frame + training number    (name shift only)",
}


def make_cases(n_known=12, n_per=8):
    """four groups, so each kind of shift is isolated instead of confounded:

        A  known name + training frame + training number    in-distribution control
        B  known name + NEW frame      + new number         frame and number range
        C  NEW name   + NEW frame      + new number         everything at once
        D  NEW name   + training frame + training number    the NAME alone

    A vs D is the comparison the original scripts could not make: they tested the first 12
    entries of mixed_corpus.NAMES under the training templates, so a model that memorised
    those 12 pairs and a model that learned to copy score identically. B and C are reported
    too, but they confound frame with name -- which is why D exists.
    """
    cases = []
    for i, name in enumerate(KNOWN_NAMES[:n_known]):
        cases.append({"gid": "A", "name": name, "place": TRAIN_PLACES[i % len(TRAIN_PLACES)],
                      "num": num4(i), "field": TRAIN_FIELD, "ask": TRAIN_ASK})
    for j in range(n_per):
        cases.append({"gid": "B", "name": KNOWN_NAMES[j], "place": NEW_PLACES[j % len(NEW_PLACES)],
                      "num": ood_number(j), "field": NEW_FIELD[j % len(NEW_FIELD)],
                      "ask": NEW_ASK[j % len(NEW_ASK)]})
    for j in range(n_per):
        cases.append({"gid": "C", "name": NEW_NAMES[j],
                      "place": NEW_PLACES[(j + 2) % len(NEW_PLACES)],
                      "num": ood_number(j + 40), "field": NEW_FIELD[(j + 1) % len(NEW_FIELD)],
                      "ask": NEW_ASK[(j + 2) % len(NEW_ASK)]})
    for j in range(n_per):
        cases.append({"gid": "D", "name": NEW_NAMES[j], "place": TRAIN_PLACES[j % len(TRAIN_PLACES)],
                      "num": num4(j + 30), "field": TRAIN_FIELD, "ask": TRAIN_ASK})
    for c in cases:
        c["field_text"] = c["field"].format(n=c["name"], p=c["place"], v=c["num"])
        c["ask_text"] = c["ask"].format(n=c["name"])
    return cases


def group_stats(per_run, gid, metric):
    """rate and Wilson CI restricted to one group, averaged over repeats."""
    ks = [v["by_group"][gid][metric][0] for v in per_run]
    n = per_run[0]["by_group"][gid][metric][1]
    k = int(round(sum(ks) / len(ks)))
    lo, hi = ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n if n else 0.0, 4),
            "ci95": [round(lo, 4), round(hi, 4)]}


def fingerprint(all_gen_ids):
    """sha256 over every generated id, in order. Two scripts that build the same prompt and
    run the same checkpoint must produce the same digest; if they do not, the difference
    between their reported rates is not a property of the model."""
    h = hashlib.sha256()
    for seq in all_gen_ids:
        h.update((",".join(str(int(i)) for i in seq) + "|").encode("ascii"))
    return h.hexdigest()[:16]


def vocab_fingerprint(enc):
    """identify the vocabulary the numbers were measured under.

    This is not decoration. oc_enc.build_char_vocab grew from 8623 to 8801 entries when
    `CORPUS_APPEND` was added (眭 and 訾 were UNK, so 眭主管 and 訾老师 encoded to the same id
    and were literally the same input). A checkpoint loaded under the wider vocab gets 178
    extra embedding rows at init, and every prompt loses its <unk> tokens -- so the SAME
    script run before and after that change produces the SAME rates with DIFFERENT token ids.
    Two numbers that agree while the ids differ are not reproducible in the sense that
    matters; the vocab hash is what makes that visible instead of invisible.
    """
    h = hashlib.sha256()
    h.update(("|".join(enc.tokens)).encode("utf-8"))
    return {"size": len(enc), "sha256_16": h.hexdigest()[:16],
            "has_ask": "<ask>" in enc.stoi, "has_ans": "<ans>" in enc.stoi,
            "corpus_chars_added": enc.meta.get("corpus_chars_added", 0),
            "has_guang": enc.meta.get("has_guang"), "has_zi": enc.meta.get("has_zi")}


def emit(out_path, payload, log):
    io.open(out_path, "w", encoding="utf-8").write(
        json.dumps(payload, indent=1, ensure_ascii=False))
    log("DONE -> %s" % out_path)
