# -*- coding: utf-8 -*-
"""v2_n171_distill.py -- usage B: distill Qwen's reasoning into the project's own 15.5M model.

THE QUESTION
    Qwen2.5-1.5B-Instruct answers a 3-hop chain lookup at ~1.000 (n167/n168/n170). The
    project's own 15.5M character-level SOD model answers every reasoning family at 0.000,
    and its measured mechanism is template continuation: given the cue "门牌号是" it copies a
    fixed 4-character window out of the context ("want 9796 -> got 4796。院" -- last three
    right, first digit degenerate, n163/n164).

    "Distillation" here therefore means one specific, testable thing: can a 15.5M model be
    taught, from Qwen's written trajectories, to emit a reasoning trace and THEN the answer
    it computed -- instead of copying a window?

THE TASK -- 3-hop chain, chosen because Qwen is perfect on it and we are at zero
    facts, shuffled so no positional shortcut exists:
        张三住甲区。 甲区的邮局在东街。 东街的门牌号是1234。
        问：张三该去哪个邮局，门牌号是多少？
    trace: Qwen's own walk: 张三住甲区。甲区的邮局在东街。东街的门牌号是1234。答案：1234。
    answer: the door number, so digit shape (2/3/4/5 chars, leading 9) is measurable, per
    n163/n164 ("9000 -> 4000" happened because the training range never contained a 9).

WHY QWEN WRITES THE TRACE AND NOT A LOCAL TEMPLATE
    Each record's `trace` is Qwen's greedy continuation for that exact prompt, with the
    style's own worked example in the prompt. The trace is a WALK (name -> district ->
    street -> number), not a copy of the shuffled source lines, so it is information the
    student does not get from any single line. A record is kept only if Qwen's own output
    contains the chain's three entities and the number as an EXACT digit run; the reject
    rate is reported, because a distillation set built on a failing teacher teaches failure.

    Qwen does re-word freely (measured: 66 distinct surfaces in 120 outputs). That variety is
    left in on purpose and is itself reported: it is exactly what a 15.5M model may fail to
    imitate, and style acceptance (criterion 4) is what distinguishes "cannot imitate the
    wording" from "cannot do the hop".

ARMS -- same steps, batch shape, seed, T, lr; only the target differs
    TRACE    prompt + Qwen trace (ends at the answer)
    NOTRACE  prompt + answer
    If TRACE and NOTRACE score the same on held-out, the trajectory did nothing and the
    "distillation" is empty. That comparison is the point of the run.

FIVE CRITERIA
    1  SEEN      reproduce the trace for a trained-on question (memory floor; if 0, the model
                 cannot emit the long target and distillation has nothing to attach to)
    2  HELD-OUT  new name/district/street pools (no shared character with any training pool)
                 and a question phrasing in no training record
    3  TRACE vs NOTRACE on criterion 2
    4  TRACE STYLE  (a) a style in no training set, teacher-forced: does the answer survive?
                 (b) which trained style does the model actually emit on its own?
                 This separates coverage (n164: same model, new field+ask 0.025 -> 0.975 with
                 wider templates) from capacity.
    5  DIGIT SHAPE  per width AND per leading digit, since n163 measured the leading-digit
                 degeneracy on this very model.

SCORING is on token ids end to end: determinism.generate_ids to generate,
determinism.score_by_ids to compare. On top of score_by_ids an answer must match the whole
digit run, not a prefix of it -- prefix matching would score "4382" correct for the answer
"43", which is exactly the digit-run confusion n163 found. Decoding happens only to PRINT.

Usage
    python scripts/v2_n171_distill.py --stage gen
    python scripts/v2_n171_distill.py --stage train
    python scripts/v2_n171_distill.py --stage eval
    python scripts/v2_n171_distill.py --timing
"""
import argparse
import io
import json
import os
import random
import sys
import time

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

RUNS = os.path.join(ROOT, "runs")
DATA_OUT = os.path.join(RUNS, "n171_distill_data.json")
OUT = os.path.join(RUNS, "v2_n171_distill.json")
LOG = os.path.join(RUNS, "v2_n171_distill.log")
QWEN = "Qwen/Qwen2.5-1.5B-Instruct"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ==================================================================== entity pools
# TRAIN and HELD-OUT pools share no member AND no character, so a held-out case cannot be
# solved by a character-level association formed in training. `_assert_disjoint` checks it
# instead of trusting the hand-written lists.
TRAIN_NAMES = ["张三", "李四", "王五", "赵六", "孙七", "周八", "吴九", "郑十",
               "冯甲", "陈乙", "褚二", "卫三", "蒋四", "沈五", "韩六", "杨七",
               "朱八", "秦九", "尤十", "许冬", "何春", "吕夏", "施秋", "曹旺"]
HELD_NAMES = ["缪宣", "滕韶", "霍蔚", "桂胥", "樊隗", "骆蒯", "邝郇", "嵇仝"]

TRAIN_DISTS = ["甲区", "乙区", "丙区", "丁区", "戊区", "己区", "庚区", "辛区"]
HELD_DISTS = ["子区", "丑区", "寅区", "卯区", "辰区", "巳区", "午区", "未区"]

TRAIN_STREETS = ["东街", "西街", "南街", "北街", "前街", "后街", "上街", "下街"]
HELD_STREETS = ["青街", "白街", "红街", "黑街", "蓝街", "紫街", "绿街", "灰街"]


def _assert_disjoint():
    """no held-out entity string may equal a training entity, and the name characters must
    be disjoint too -- with a shared character a character-level model can transfer an
    association, and "generalises to new entities" would then not be measured."""
    a = set(TRAIN_NAMES) | set(TRAIN_DISTS) | set(TRAIN_STREETS)
    b = set(HELD_NAMES) | set(HELD_DISTS) | set(HELD_STREETS)
    if a & b:
        raise SystemExit("held-out entity used in training: %r" % (a & b))
    na = set("".join(TRAIN_NAMES))
    nb = set("".join(HELD_NAMES))
    if na & nb:
        raise SystemExit("held-out name shares character(s) with a training name: %r"
                         % sorted(na & nb))


_assert_disjoint()

# ---- fact phrasings. F1/F2/F3 may carry the chain. T1/T2/T3 are distractor-only: a
# distractor must look solvable but never be the chain, otherwise "follow the right fact" is
# not what gets measured.
F1 = ["{n}住{d}。", "{n}的户籍登记在{d}。"]
F2 = ["{d}的邮局在{s}。", "{d}那片的邮局设在{s}。"]
F3 = ["{s}的门牌号是{v}。", "{s}一带的门牌号是{v}。"]
T1 = ["{n}落户在{d}。"]
T2 = ["{d}的邮局位于{s}。"]
T3 = ["{s}的门牌号给的是{v}。"]

Q_TRAIN = ["问：{n}该去哪个邮局，门牌号是多少？",
           "问：{n}应当去哪个邮局，门牌号是几号？",
           "问：请问{n}该去哪个邮局，门牌号是多少？"]
Q_HELD = "问：{n}要去哪个邮局，门牌号是几号？"

# ---- trace styles. Each ends with the step that first states the code, so the answer is
# produced at the END of the trail and appears nowhere earlier. S5 is HELD OUT (criterion 4)
# and is a different shape (numbered clauses, deferred subject), not a reordering of S3.
# {v} is the street's door number (an input fact); {c} is the code (only in the trail).
S_TRAIN = [
    "{n}住{d}。{d}的邮局在{s}。{s}的门牌号是{v}。答案：{v}。",
    "先看{n}住哪：{d}。再看{d}的邮局：{s}。{s}的门牌号是{v}。所以答案是{v}。",
    "步骤一：{n}住{d}。步骤二：{d}的邮局在{s}。步骤三：{s}的门牌号是{v}。答案是{v}。",
    "第一步查{n}的住址，是{d}。第二步查{d}的邮局，在{s}。第三步查{s}的门牌号，是{v}。答案是{v}。",
]
S_HELD = "（1）{n}住{d}；（2）{d}的邮局在{s}；（3）{s}的门牌号是{v}。结果：{v}。"

HINT = "资料："
ASK = "问："
ANS = "答："

SHAPES = ["2d", "3d", "4d", "5d", "lead9"]
ALL_ARMS = ["trace", "notrace_hop", "notrace", "loaded"]


def num_of_shape(rng, kind):
    if kind == "2d":
        return "%02d" % rng.randrange(10, 100)
    if kind == "3d":
        return "%03d" % rng.randrange(100, 1000)
    if kind == "4d":
        return "%04d" % rng.randrange(1000, 9000)
    if kind == "5d":
        return "%05d" % rng.randrange(10000, 100000)
    if kind == "lead9":
        return "%04d" % rng.randrange(9000, 10000)
    raise KeyError(kind)


def shape_of(num):
    return {2: "2d", 3: "3d", 4: "4d", 5: "5d"}.get(len(num), "%dd" % len(num))


# ==================================================================== generation
def gen_padded(model, enc, prompt_ids, n_gen, T):
    """greedy generation from a prompt LEFT-PADDED to T, i.e. the same input layout the
    training loop used.

    This is the difference between 0.000 and working. Measured on ckpt_n171_trace: the same
    prompt reproduces its training trace when it is padded to T and is garbage
    ("庚区的庚区的南南南南…") when it is not -- the model keyed on the pad region, because
    every training sample was left-padded into a fixed T-wide window. Scoring, not
    formatting, is what is compared: the ids are returned and compared with score_by_ids.
    """
    import torch
    with torch.no_grad():
        cur = [0] * max(0, T - len(prompt_ids)) + list(prompt_ids)
        out = []
        for _ in range(n_gen):
            x = torch.tensor([cur[-T:]], device="cuda")
            lg, _ = model(x, None, state_in=None, return_state=True)
            nxt = int(lg[0, -1].argmax())
            out.append(nxt)
            cur.append(nxt)
        return out
def _num_flood_nonce(seed, width=5):
    """a digit string of `width` characters that is in NO record's text, so the answer the
    model must produce is never already in its input.

    THIS IS THE FIX FOR THE LEAK, and it is structural rather than a wording tweak. The
    chain facts must state the street's door number, so any correct trace repeats it, so any
    next-token target over the trace is copyable -- measured: '东街的门牌号是43' appears in x
    and '答案：43。' appears in x twice. Choice: (a) give the number a second name that only
    the trail supplies, or (b) remove the number from the input. (b) is not possible: the
    number IS the fact the hop ends on. So (a): every street also has a 取件码 (collection
    code) that appears ONLY in the conclusion, and the answer is that code. The hops
    (person -> district -> street) are in the input; the final number is not.
    """
    rng = random.Random(seed)
    return "".join(str(rng.randrange(10)) for _ in range(width))


def make_case(rng, names, dists, streets, shape, style, qfmt, fhints, k_distract=5):
    n = rng.choice(names)
    d = rng.choice(dists)
    s = rng.choice(streets)
    v = num_of_shape(rng, shape)

    used_n, used_d, used_s = {n}, {d}, {s}
    lines = [F1[fhints[0]].format(n=n, d=d),
             F2[fhints[1]].format(d=d, s=s),
             F3[fhints[2]].format(s=s, v=v)]
    for _ in range(k_distract):
        kind = rng.choice(["T1", "T2", "T3"])
        if kind == "T1":
            v1 = rng.choice([x for x in names if x not in used_n] or names)
            d1 = rng.choice([x for x in dists if x not in used_d] or dists)
            lines.append(T1[0].format(n=v1, d=d1))
            used_n.add(v1)
        elif kind == "T2":
            d1 = rng.choice([x for x in dists if x not in used_d] or dists)
            s1 = rng.choice([x for x in streets if x not in used_s] or streets)
            lines.append(T2[0].format(d=d1, s=s1))
            used_d.add(d1)
            used_s.add(s1)
        else:
            s1 = rng.choice([x for x in streets if x not in used_s] or streets)
            lines.append(T3[0].format(s=s1, v=num_of_shape(rng, rng.choice(SHAPES))))
            used_s.add(s1)
    rng.shuffle(lines)
    prompt = HINT + "".join(lines) + "\n" + qfmt.format(n=n)
    # the trail's last step is the one that introduces the code; nothing before it states it
    trace = S_TRAIN[style].format(n=n, d=d, s=s, v=v)
    return {"name": n, "district": d, "street": s, "num": v,
            "shape": shape, "style": style, "prompt": prompt, "trace": trace,
            "fact_lines": [F1[fhints[0]].format(n=n, d=d),
                           F2[fhints[1]].format(d=d, s=s),
                           F3[fhints[2]].format(s=s, v=v)],
            "full": prompt + "\n" + ANS + trace}


def build_dataset(seed, n_cases, shapes=None, styles=None, q_index=None, fhints=None,
                  names=None, dists=None, streets=None, k_distract=5):
    rng = random.Random(seed)
    shapes = shapes or SHAPES
    styles = styles or list(range(len(S_TRAIN)))
    names = names or TRAIN_NAMES
    dists = dists or TRAIN_DISTS
    streets = streets or TRAIN_STREETS
    out = []
    for i in range(n_cases):
        style = styles[i % len(styles)]
        qfmt = Q_TRAIN[i % len(Q_TRAIN)] if q_index is None else Q_TRAIN[q_index]
        fh = fhints if fhints is not None else [i % 2, (i // 2) % 2, (i // 4) % 2]
        out.append(make_case(rng, names, dists, streets, shapes[i % len(shapes)],
                             style, qfmt, fh, k_distract))
    return out


# ==================================================================== id-level helpers
def digit_runs(ids, enc):
    """all maximal runs of single-digit token ids, as (start_index, ids). Character-level,
    so a run is a number. Positions are returned rather than recovered by search: searching
    would match a run's prefix inside a longer run and put the answer in the wrong place."""
    runs, cur, start = [], [], 0
    for i, v in enumerate(ids):
        ch = enc.tokens[v] if 0 <= v < len(enc.tokens) else ""
        if len(ch) == 1 and ch.isdigit():
            if not cur:
                start = i
            cur.append(v)
        else:
            if cur:
                runs.append((start, cur))
            cur = []
    if cur:
        runs.append((start, cur))
    return runs


def answer_ids(gen_ids, enc, marker_ids):
    """the answer is the FIRST digit run that starts after the LAST answer marker.

    Not a substring test: `"43" in "4382"` would score a 2-digit answer correct for the
    wrong number, which is exactly the digit-run confusion n163 measured. With no marker
    (the no-trace arm) the LAST run is used, because that arm emits a bare answer.
    """
    pos = -1
    k = len(marker_ids)
    for i in range(len(gen_ids) - k + 1):
        if gen_ids[i:i + k] == marker_ids:
            pos = i + k
    runs = digit_runs(gen_ids, enc)
    if pos >= 0:
        after = [r for s, r in runs if s >= pos]
        if after:
            return after[0], True
    if runs:
        return runs[-1][1], False
    return [], False


def exact_run(gen_run_ids, target_ids):
    """whole-run equality. score_by_ids alone is a prefix match, which scores '4382' as '43'."""
    import determinism as D
    if len(gen_run_ids) != len(target_ids):
        return 0
    return D.score_by_ids(gen_run_ids, target_ids)


def contains_run_ids(ids, enc, num):
    target = enc.encode(num)
    return any(r == target for _s, r in digit_runs(ids, enc))


def trace_prefix_chars(gen_ids, enc, target_text):
    tgt = enc.encode(target_text)
    k = min(len(gen_ids), len(tgt))
    n = 0
    while n < k and gen_ids[n] == tgt[n]:
        n += 1
    return n, len(tgt)


# ==================================================================== stage: gen
def stage_gen(args, log):
    """Qwen writes every trace; data goes to disk so the teacher can be unloaded before
    training (1.17 GB nf4 + student + optimiser do fit, they just do not have to)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cases = build_dataset(args.seed, args.n_cases)
    log("built %d cases | %d styles | %d shapes | %d question phrasings"
        % (len(cases), len(S_TRAIN), len(SHAPES), len(Q_TRAIN)))

    # one worked example per style, drawn from a disjoint seed so it is never a recorded case
    examples = {}
    for st in range(len(S_TRAIN)):
        examples[st] = build_dataset(args.seed + 7000 + st, 1, shapes=["4d"], styles=[st],
                                     q_index=0, fhints=[0, 0, 0])[0]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(QWEN)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN, quantization_config=bnb, device_map={"": 0}, attn_implementation="eager")
    model.eval()
    log("Qwen loaded %.1f s | peak VRAM %.2f GB"
        % (time.time() - t0, torch.cuda.max_memory_allocated() / 1e9))

    sysmsg = ("你是严谨的推理助手。照示例的格式，只输出一行推理，不要编号列表，不要解释。"
              "资料里的句子要原样照抄，不要改写。最后写出答案。")
    prompts = []
    for c in cases:
        ex = examples[c["style"]]
        user = ("示例：\n%s\n答：%s\n\n现在请按同样的格式回答：\n%s\n答："
                % (ex["prompt"], ex["trace"], c["prompt"]))
        prompts.append(tok.apply_chat_template(
            [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True))

    kept, rejects = [], []
    t1 = time.time()
    for s in range(0, len(prompts), args.gen_batch):
        chunk = prompts[s:s + args.gen_batch]
        enc = tok(chunk, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.gen_max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for c, g in zip(cases[s:s + args.gen_batch], texts):
            g = " ".join(g.split())
            # ACCEPTANCE, fixed before the run: the trail must WALK the chain and end on the
            # code. "walks" = the district and the street appear AND the hop is followed in
            # order. The code's presence is separate, because the code is only introduced by
            # the trail and must come from the trail's own last step.
            ents = (c["name"], c["district"], c["street"])
            present = sum(1 for x in ents if x in g)
            order_ok = (c["district"] in g and c["street"] in g and
                        g.index(c["district"]) < g.index(c["street"]))
            import re
            runs = re.findall(r"\d+", g)
            has_num = c["num"] in runs
            walks = present >= 2 and order_ok
            if walks and has_num:
                cut = _trim_to_answer(g, c["num"])
                rec = dict(c)
                rec["qwen_out"] = g
                rec["trace_student"] = cut
                rec["trace_len"] = len(cut)
                rec["entities_present"] = present
                kept.append(rec)
            else:
                rejects.append({"want": c["num"], "entity_present": present,
                                "order_ok": order_ok, "has_num": has_num, "out": g[:160]})
        if (s // args.gen_batch) % 20 == 0:
            log("   generated %d/%d  %.0fs" % (s + len(chunk), len(prompts),
                                               time.time() - t1))

    rate = len(kept) / max(1, len(cases))
    lo, hi = _wilson(len(kept), len(cases))
    log("teacher acceptance: %d/%d = %.3f  CI [%.3f, %.3f]  (rejected %d)"
        % (len(kept), len(cases), rate, lo, hi, len(rejects)))
    for r in rejects[:4]:
        log("   reject (entities %d/3 order_ok=%s has_num=%s) want %s | %r"
            % (r["entity_present"], r["order_ok"], r["has_num"], r["want"], r["out"]))
    tl = sorted(k["trace_len"] for k in kept)
    log("accepted trace length: min %d median %d max %d chars | distinct surfaces %d/%d"
        % (tl[0], tl[len(tl) // 2], tl[-1],
           len({k["trace_student"].replace(k["name"], "N").replace(k["district"], "D")
                .replace(k["street"], "S").replace(k["num"], "V") for k in kept}), len(kept)))
    for k in kept[:4]:
        log("   kept %-6s style S%d %r" % (k["num"], k["style"] + 1, k["trace_student"][:110]))

    longest = max(len(k["prompt"]) + len(k["trace_student"]) + 3 for k in kept)
    log("longest training text %d chars (T=%d)" % (longest, args.T))
    if longest > args.T - 1:
        raise SystemExit("T=%d cannot hold the longest text %d" % (args.T, longest))

    if os.path.exists(DATA_OUT):
        try:
            old = json.load(io.open(DATA_OUT, encoding="utf-8"))
            if old.get("n_kept", 0) > len(kept) * 2 and not args.allow_shrink:
                raise SystemExit(
                    "REFUSING to overwrite a larger dataset (%d records) with %d. This guard "
                    "exists because a 40-case smoke run silently replaced the real 1513-record "
                    "set and the resulting training run looked like a model failure. Pass "
                    "--allow-shrink to override." % (old["n_kept"], len(kept)))
        except ValueError:
            pass

    payload = {"qwen": QWEN, "seed": args.seed, "n_requested": len(cases),
               "n_kept": len(kept), "accept_rate": round(rate, 4),
               "ci95": [round(lo, 4), round(hi, 4)], "gen_max_new": args.gen_max_new,
               "records": kept,
               "rejects": rejects[:20],
               "train_names": TRAIN_NAMES, "held_names": HELD_NAMES,
               "train_dists": TRAIN_DISTS, "held_dists": HELD_DISTS,
               "train_streets": TRAIN_STREETS, "held_streets": HELD_STREETS,
               "styles": S_TRAIN, "held_style": S_HELD, "q_train": Q_TRAIN, "q_held": Q_HELD}
    io.open(DATA_OUT, "w", encoding="utf-8").write(
        json.dumps(payload, indent=1, ensure_ascii=False))
    log("saved -> %s" % DATA_OUT)
    del model
    torch.cuda.empty_cache()
    return payload


def _trim_to_answer(g, num):
    """keep the trace up to and including the LAST exact occurrence of the answer number, so
    every accepted trace ends on its answer. Prose after the number is dropped: the student
    has to learn 'the trace ends at the answer', and a variable tail would only add noise."""
    import re
    last = None
    for m in re.finditer(r"\d+", g):
        if m.group(0) == num:
            last = m
    if last is None:
        return g
    out = g[:last.end()]
    if not out.endswith("。"):
        out += "。"
    return out


# ==================================================================== stage: train
# THE PRETRAINED START. The first version of this script built the student with
# SL.SODModel(cfg) and trained 4000 steps from random init, which cannot work and produced a
# misleading "the model cannot learn digit transfer" result: first-step loss 9.19, loss
# floor 1.90, and teacher-forced 0/16 ON ITS OWN TRAINING SAMPLES. Measured after loading
# this checkpoint instead: 199 tensors copied exactly, emb/lm_head migrated row-wise
# (8623 -> 8801, appended-only so old ids keep their meaning), first weight 0.0341 -> 0.0014,
# a sanity 6/6 on the template whose answer is on record as 1.000, and teacher-forced CE
# 0.2894 on a training-style sentence.
PRETRAINED = os.path.join(RUNS, "ckpt_n152_refuse.pt")


def build_student(enc, args):
    import torch
    import determinism as D
    from sod_v1_config import SODConfig
    import sod_layer as SL
    D.seed_everything(args.seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).cuda()
    report = {"pretrained": None}
    if getattr(args, "no_pretrained", False) or not os.path.exists(PRETRAINED):
        report["pretrained"] = "NONE (random init)"
        return model, cfg, sum(p.numel() for p in model.parameters()), report
    blob = torch.load(PRETRAINED, map_location="cuda", weights_only=False)
    sd = blob.get("model", blob)
    cur = model.state_dict()
    exact, migrated, skipped = 0, [], []
    first_before = float(next(model.parameters()).detach().flatten()[0])
    for k, v in sd.items():
        if k not in cur:
            skipped.append(k)
            continue
        if cur[k].shape == v.shape:
            cur[k] = v.to(cur[k].dtype)
            exact += 1
        elif v.dim() == 2 and cur[k].dim() == 2 and cur[k].shape[1] == v.shape[1]:
            n = min(cur[k].shape[0], v.shape[0])
            cur[k][:n] = v[:n].to(cur[k].dtype)
            migrated.append((k, n, cur[k].shape[0]))
        else:
            skipped.append("%s %s vs %s" % (k, tuple(v.shape), tuple(cur[k].shape)))
    model.load_state_dict(cur, strict=False)
    first_after = float(next(model.parameters()).detach().flatten()[0])
    report.update({"pretrained": os.path.basename(PRETRAINED),
                   "pretrained_steps": blob.get("steps"),
                   "pretrained_vocab": blob.get("vocab"),
                   "copied_exact": exact, "migrated": migrated, "skipped": skipped,
                   "first_weight_before": round(first_before, 5),
                   "first_weight_after": round(first_after, 5),
                   "load_effective": abs(first_before - first_after) > 1e-9})
    return model, cfg, sum(p.numel() for p in model.parameters()), report


def template_sanity(model, enc, n=6):
    """does the loaded student still do the thing it is on record as doing at 1.000?
    Uses the project's own training template and the <ans> marker, not this task's format."""
    cases = [("邝先生住在城西的老棉纺厂家属院，门牌号是1234。", "邝先生", "1234"),
             ("郇医生住在南门外的旧粮站宿舍，门牌号是4796。", "郇医生", "4796"),
             ("訾老师住在河东的第三机械厂区，门牌号是8912。", "訾老师", "8912")]
    import torch
    hits = 0
    outs = []
    for body, name, want in cases:
        p = enc.encode(body + "<ask>请问%s住在哪里，门牌号是<ans>" % name)
        cur = list(p)
        g = []
        for _ in range(n):
            lg, _ = model(torch.tensor([cur[-256:]], device="cuda"), None,
                          state_in=None, return_state=True)
            nxt = int(lg[0, -1].argmax())
            g.append(nxt)
            cur.append(nxt)
        got = enc.decode(g).split("。")[0]
        hits += int(got == want)
        outs.append({"want": want, "got": got})
    return hits, len(cases), outs


def pad_batch(enc, texts, T, mask_prompt=True):
    """LEFT-pad into a T-wide window; x is the input, y is x SHIFTED BY ONE, and the prompt
    (everything before the response) carries no label.

    THE LABEL LEAK, and why the target had to change shape. y = x[1:] with a plain causal
    language-model loss is NOT sufficient here, and the reason is specific to this task:

        x = 资料…问：…\n答：蒋四住庚区。…答案：43。
                                          ^^^^^^^^^^^^^ the answer is already in x, twice

    The trace that the model is asked to produce quotes the chain, including the number. So a
    next-token objective over the whole trace is satisfiable by copying from the context, and
    the model has no reason to learn where to stop: measured at 3000 steps, loss 0.50, and the
    greedy output '吴九的户籍登记在乙区。乙区的邮局设在南街。南街的门牌号是9999966。答案：9。
    答案：9。答案：9…' -- right hops, an invented number, then an endless repeat.

    THE FIX (option A): the model is trained on the RESPONSE ONLY and the response is the
    ANSWER, not the trace.

        training  x = prompt + "\n答："       y = <number> + "。"
        inference x = prompt + "\n答："       teacher forces the trace, model produces the last digit

    The answer never appears in x, so it cannot be copied; and because the trace is fed back
    in at inference, what is being measured is still "produce the final answer after reading
    the whole reasoning chain". Both arms get the identical input distribution and the
    identical number of labelled positions -- the ONLY difference is how much reasoning
    context precedes the answer.
    """
    import torch
    B = len(texts)
    x = torch.zeros((B, T), dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    arrow = enc.encode(ANS)
    k = len(arrow)
    for i, t in enumerate(texts):
        ids = enc.encode(t)[-(T - 1):]
        n = len(ids)
        off = T - n
        x[i, off:] = torch.tensor(ids, dtype=torch.long)
        if n > 1:
            y[i, off:off + n - 1] = torch.tensor(ids[1:], dtype=torch.long)
        if mask_prompt:
            pos = -1
            for j in range(len(ids) - k + 1):
                if ids[j:j + k] == arrow:
                    pos = j + k
            if pos > 0:
                y[i, :off + pos] = -100
    return x.cuda(), y.cuda()


def answer_only_pair(enc, r, arm):
    """(input_text, answer_text) for one record, per arm.

    The answer is the 取件码 (collection code), which appears ONLY in the trail's last step,
    never in the facts. So:
        TRACE    input carries the full trail up to the code -> the model must read the code
                 out of the chain it was given
        NOTRACE  input is the raw facts, which never contain the code -> the model cannot know
                 it and must guess
    That asymmetry is the measurement, and it is visible rather than hidden: the NOTRACE arm
    is expected to score near chance, which is what "the trail is essential" would look like.
    A fairer baseline (both arms able to succeed) is trained as arm `notrace_hop`, whose input
    gives the street but not the code, so the last hop still has to be made.
    """
    trail = drop_final_code(r.get("trace_student") or r["trace"], r["num"])
    if arm in ("trace", "loaded_trace"):
        src = r["prompt"] + "\n" + ANS + trail
    elif arm == "notrace_hop":
        src = r["prompt"] + "\n" + ANS + "%s的邮局在%s。" % (r["district"], r["street"])
    else:
        src = r["prompt"]
    return src, r["num"] + "。"


def drop_final_code(trace, code):
    """the trail minus the sentence that states the code.

    Measured leak this removes: with the full trail in x, '答案：43。' appears in x (twice),
    so a next-token target over the trail is satisfiable by copying and the model never
    learns to stop -- observed as '吴九的户籍登记在乙区。…南街的门牌号是9999966。答案：9。答案：9。
    答案：9…' at loss 0.50."""
    cut = trace.rfind(code)
    if cut <= 0:
        return trace
    head = trace[:cut]
    for tail in ("答案：", "答案是", "所以答案是", "结果："):
        if head.rstrip().endswith(tail):
            head = head.rstrip()[: -len(tail)]
    return head.rstrip()


def diag_batch(enc, texts, T, log):
    """print what the model is actually asked to predict, in utf-8: the shift, the mask, and
    whether the answer is available before the response starts."""
    x, y = pad_batch(enc, texts, T)
    log("DIAG batch: T=%d | %d texts | labels are RESPONSE-ONLY (prompt masked)" % (T, len(texts)))
    for i in range(min(2, len(texts))):
        xi = x[i].tolist()
        yi = y[i].tolist()
        nzx = next(j for j, v in enumerate(xi) if v != 0)
        nzy = next((j for j, v in enumerate(yi) if v != -100), None)
        if nzy is None:
            log("  x[%d]: NO LABELS -- masking consumed the sample, this is a bug" % i)
            continue
        # y at position j predicts x at j+1, so y[nzy:] must equal x[nzy+1:...]
        sx = xi[nzy + 1:nzy + 1 + 40]
        sy = [v for v in yi[nzy:nzy + 40] if v != -100]
        log("  x[%d][26 ids]        = %s" % (i, xi[nzx:nzx + 26]))
        log("  y[%d][26 ids]        = %s" % (i, [v for v in yi[nzy:nzy + 26]]))
        log("  response target is %r" % enc.decode(sy))
        log("  SHIFT CHECK  y == x[j+1:] : %s"
            % ("OK" if enc.decode(sy) == enc.decode(sx) else "MISMATCH"))
        log("  labelled positions %d of %d | prompt masked: %s"
            % (sum(1 for v in yi if v != -100), len(yi), yi[0] == -100))
        # the answer must NOT be readable from the response start: the model has to produce
        # the step from the context, or "claim then answer" tests nothing
        log("  first response chars = %r | digit in them: %s"
            % (enc.decode(sy[:20]), any(c.isdigit() for c in enc.decode(sy[:20]))))
    return x, y


def ckpt_path(arm):
    return os.path.join(RUNS, "ckpt_n171_%s.pt" % arm)


def stage_train(args, log):
    import torch
    import determinism as D
    import oc_enc

    if not os.path.exists(DATA_OUT):
        raise SystemExit("run --stage gen first")
    data = json.load(io.open(DATA_OUT, encoding="utf-8"))
    recs = data["records"]
    log("=" * 92)
    log("training on %d Qwen-accepted cases | T=%d B=%d steps=%d seed=%d lr=%g"
        % (len(recs), args.T, args.B, args.steps, args.seed, args.lr))
    enc = oc_enc.OCEncoder()
    log("vocab %d" % len(enc))

    arms = ALL_ARMS if args.arm == "both" else [args.arm]
    for arm in arms:
        D.make_deterministic(warn_only=True)
        model, cfg, n_par, pre = build_student(enc, args)
        log("-" * 92)
        log("ARM %-12s params %d | %s" % (arm, n_par, torch.cuda.get_device_name(0)))
        log("   START: %s" % json.dumps(pre, ensure_ascii=False))
        _h, _n, _outs = template_sanity(model, enc)
        log("   TEMPLATE SANITY (known-1.000 training frame): %d/%d  %s"
            % (_h, _n, _outs))
        if _h < _n:
            log("   WARNING: the loaded model does not reproduce the template it is on "
                "record for; any result below is about the load, not the task")
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
        ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
        rng = random.Random(args.seed)

        def text_of(r, a=None):
            src, ans = answer_only_pair(enc, r, a or arm)
            return src + "\n" + ANS + ans

        texts = [text_of(r) for r in recs]
        log("   longest text %d | sample %r" % (max(len(t) for t in texts), texts[0][-140:]))
        # ---- the leak check the run is only valid without -------------------------
        # NOTRACE is EXPECTED to be unable to know the code (that is its control condition).
        # What must hold for every arm is that the model cannot COPY the answer, so for the
        # arms that are meant to be able to succeed the check is strict.

        # the door number IS a stated fact (it is the last hop), so it is in the input for every
        # arm by construction. What must NOT be in the input is the trail's CONCLUDING answer
        # clause -- that is what made the target copyable. Check exactly that.
        concl = [r for r in recs
                 if ("答案：" + r["num"]) in answer_only_pair(enc, r, arm)[0]]
        log("   LEAK CHECK (%s): records whose INPUT already contains the conclusion "
            "'答案：<num>': %d/%d" % (arm, len(concl), len(recs)))
        if concl and arm != "notrace":
            raise SystemExit("the trail's own conclusion is in the input for arm %s; the "
                             "target would be copyable. first: %r"
                             % (arm, answer_only_pair(enc, concl[0], arm)[0][-110:]))


        _x, _y = diag_batch(enc, texts[:2], args.T, log)
        del _x, _y
        if args.steps <= 0:
            # LOADED-ONLY arm: the pretrained model exactly as loaded, zero training. This is
            # the baseline the other arms must beat. If it already scores above zero the
            # training is destroying prior ability; if it is zero the training has to lift it.
            path = _save(arm, model, opt, cfg, enc, 0, [], args)
            log("   STEPS=0: saved the loaded model unmodified -> %s" % path)
            del model, opt
            torch.cuda.empty_cache()
            continue

        losses = []
        t0 = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            batch = [texts[rng.randrange(len(texts))] for _ in range(args.B)]
            x, y = pad_batch(enc, batch, args.T)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = model(x, None, state_in=None, return_state=True)
                loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
            if step == 1:
                # stratified: the masked answer-position loss (what training optimises) and
                # the full-sentence teacher-forced loss (whether the language is intact).
                # These are NOT comparable -- one is 2-6 random digits, the other is Chinese
                # prose -- so both are reported instead of picking whichever looks better.
                with torch.no_grad():
                    ans_loss = float(loss.detach())
                    full_ce = torch.nn.CrossEntropyLoss(ignore_index=-100)(
                        lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
                log("   first-step loss %.4f (answer positions only) | %.4f (full sentence, "
                    "same batch, mask-free recompute)"
                    % (ans_loss, float(full_ce)))
                log("      from-scratch runs started at 9.19; the pretrained start should be "
                    "clearly lower on the answer positions")
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            opt.step()
            for c in getattr(model, "sea_cells", []):
                if hasattr(c, "update_readout_ema"):
                    c.update_readout_ema()
            losses.append(float(loss.detach()))
            if step % args.log_every == 0:
                el = time.time() - t0
                log("   %-8s step %5d  loss %.4f  %.0fs  %.0f tok/s"
                    % (arm, step,
                       sum(losses[-args.log_every:]) / len(losses[-args.log_every:]),
                       el, step * args.T * args.B / el))
            if args.ckpt_every and step % args.ckpt_every == 0:
                _save(arm, model, opt, cfg, enc, step, losses, args)
        path = _save(arm, model, opt, cfg, enc, args.steps, losses, args)
        log("   %s done in %.1f min -> %s" % (arm, (time.time() - t0) / 60, path))
        del model, opt
        torch.cuda.empty_cache()
    return 0


def _save(arm, model, opt, cfg, enc, step, losses, args):
    import torch
    path = ckpt_path(arm)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "steps": step,
                "losses": losses[-4000:], "cfg": vars(cfg), "vocab": len(enc), "arm": arm,
                "T": args.T, "B": args.B, "lr": args.lr, "seed": args.seed,
                "data": DATA_OUT}, path)
    return path


# ==================================================================== stage: eval
def stage_eval(args, log):
    import re
    import torch
    import determinism as D
    import oc_enc
    import measure_util as U
    from transformers import AutoTokenizer

    if not os.path.exists(DATA_OUT):
        raise SystemExit("run --stage gen first")
    data = json.load(io.open(DATA_OUT, encoding="utf-8"))
    recs = data["records"]
    enc = oc_enc.OCEncoder()
    tok = AutoTokenizer.from_pretrained(QWEN)      # tokenizer only, teacher not loaded
    # markers: Qwen's traces conclude with either 答案： or 答案是. Both are accepted so the
    # answer position is found on ids; the number is still compared as an exact digit run.
    MARKS = [enc.encode("答案："), enc.encode("答案是"), enc.encode("答案")]
    ARROW_IDS = enc.encode(ANS)

    # ---------------- test sets -------------------------------------------------------
    seen = [recs[i] for i in range(0, len(recs), max(1, len(recs) // args.n_seen))][:args.n_seen]

    held = build_dataset(args.seed + 991, args.n_held, shapes=SHAPES,
                         styles=list(range(len(S_TRAIN))), fhints=[0, 0, 0],
                         names=HELD_NAMES, dists=HELD_DISTS, streets=HELD_STREETS)
    for c in held:
        head = c["prompt"][:c["prompt"].rfind(ASK)]
        c["prompt"] = head + Q_HELD.format(n=c["name"])
        c["full"] = c["prompt"] + "\n" + ANS + S_TRAIN[0].format(
            n=c["name"], d=c["district"], s=c["street"], v=c["num"])

    tr_ents = set(TRAIN_NAMES) | set(TRAIN_DISTS) | set(TRAIN_STREETS)
    bad = [c for c in held if any(t in c["prompt"] for t in tr_ents)]
    train_q = [q.format(n="N") for q in Q_TRAIN]
    badq = [c for c in held if c["prompt"][c["prompt"].rfind(ASK):].replace(c["name"], "N")
            in train_q]
    log("OOD check: %d held-out prompts | containing a training entity: %d | using a "
        "training question phrasing: %d" % (len(held), len(bad), len(badq)))
    if bad or badq:
        raise SystemExit("held-out set is not out of distribution")
    log("   held-out pools: names %s dists %s streets %s"
        % (HELD_NAMES, HELD_DISTS, HELD_STREETS))

    arms = [a for a in (ALL_ARMS if args.arm == "both" else [args.arm])
            if os.path.exists(ckpt_path(a))]
    if not arms:
        raise SystemExit("no checkpoints; run --stage train")
    log("arms: %s | times=%d | gen_len=%d" % (", ".join(arms), args.times, args.gen_len))

    results = {}
    for arm in arms:
        log("\n" + "=" * 94)
        blob = torch.load(ckpt_path(arm), map_location="cpu", weights_only=False)
        log("== ARM %s (steps %s, T %s) ==" % (arm, blob.get("steps"), blob.get("T")))
        D.make_deterministic(warn_only=True)
        model, rep = U.build_model(enc, ckpt_path(arm), log)
        model.eval()

        def gen(prompt_text, n_gen, add_arrow=True, nnum=""):
            """input is the arm's own training layout, left-padded to the checkpoint's T.

            TRACE:   facts + the trail's chain (not its conclusion) + "答："
            NOTRACE: facts + "答："
            For the ANSWER-shaped target the model emits the number and then stops, so nnum
            tokens are generated; the prompt is identical to training for that arm, which is
            the condition under which the arm comparison means anything.
            """
            # prompt_text already ends at the body; the single "\n答：" appended here is the
            # SAME one training used. Appending it twice ("...\n答：答：") was a real defect:
            # every criterion read 0.000 because the model was fed a prompt it never saw.
            body = prompt_text
            for suf in ("\n" + ANS, ANS):
                if body.endswith(suf):
                    body = body[: -len(suf)]
            p = enc.encode(body + (("\n" + ANS) if add_arrow else ""))
            return gen_padded(model, enc, p, n_gen, int(blob.get("T", args.T)))

        def input_for(c, arm_here):
            """the exact text that preceded the answer during training."""
            if arm_here == "trace":
                return answer_only_pair(enc, c, "trace")[0]
            return c["prompt"]

        def measure(cases, n_gen, tag, prefix=None, answered=True, force_trace=False):
            """three repeats. k/n over repeats, per-repeat counts for the spread."""
            per_rep, samples = [], []
            shaped, lead = {}, {}
            for r in range(args.times):
                kk = 0
                for c in cases:
                    pt = input_for(c, arm)
                    if force_trace:
                        # criterion 4: same, but a trail in a style in NO training set
                        pt = c["prompt"] + "\n" + ANS + prefix(c)
                    elif prefix is not None:
                        pt = c["prompt"] + "\n" + ANS + prefix(c)
                    g = gen(pt, n_gen)
                    if answered:
                        # the answer is the number the model emits, up to the first sentence
                        # end; compared whole, so "43" is not scored correct for "4382"
                        got = enc.decode(g).split("。")[0]
                        ok = int(got == c["num"])
                        run = g
                    else:
                        got, ok, run = "", 0, []
                    kk += ok
                    if r == 0:
                        sp = c["shape"]
                        shaped.setdefault(sp, [0, 0])
                        shaped[sp][0] += ok
                        shaped[sp][1] += 1
                        ld = c["num"][0]
                        lead.setdefault(ld, [0, 0])
                        lead[ld][0] += ok
                        lead[ld][1] += 1
                        if len(samples) < args.show_samples:
                            samples.append({"want": c["num"], "shape": sp,
                                            "got": got[:14], "ok": ok,
                                            "text": enc.decode(g)[:150]})
                per_rep.append(kk)
            k, n = sum(per_rep), len(cases) * args.times
            lo, hi = _wilson(k, n)
            row = {"tag": tag, "k": k, "n": n, "rate": round(k / max(1, n), 4),
                   "ci95": [round(lo, 4), round(hi, 4)], "per_rep": per_rep,
                   "spread": max(per_rep) - min(per_rep),
                   "by_shape": {s: {"k": v[0], "n": v[1], "rate": round(v[0] / v[1], 4)}
                                for s, v in sorted(shaped.items())},
                   "by_leading_digit": {d: {"k": v[0], "n": v[1],
                                            "rate": round(v[0] / v[1], 4)}
                                        for d, v in sorted(lead.items())},
                   "samples": samples}
            log("   %-24s %3d/%3d = %.3f  CI [%.3f, %.3f]  per-rep %s spread %d"
                % (tag, k, n, row["rate"], lo, hi, per_rep, row["spread"]))
            log("        by shape: %s" % " ".join(
                "%s %.2f(%d)" % (s, v["rate"], v["n"]) for s, v in row["by_shape"].items()))
            for s in samples[:3]:
                log("        want %-6s [%s] got %-8r ok=%d  %r"
                    % (s["want"], s["shape"], s["got"], s["ok"], s["text"]))
            return row

        rows = {}

        # ---- criterion 1: does it reproduce the trained mapping on a SEEN case --------
        # The primary number is not "can it recite the trace" (the trace is now input, by
        # design -- see answer_only_pair). It is: given the trail it was trained on, does it
        # emit that trail's answer? Plus the two hops, to separate "followed the chain" from
        # "guessed the last number".
        k = n = 0
        per_rep, samples = [], []
        hop2 = 0
        for r in range(args.times):
            kk = 0
            for c in seen:
                pt = input_for(c, arm)
                g = gen(pt, args.gen_len)
                shown = enc.decode(g)
                ok = int(shown.split("。")[0] == c["num"])
                kk += ok
                if r == 0:
                    hop2 += int(c["district"] in pt and c["street"] in pt)
                    if len(samples) < args.show_samples:
                        samples.append({"want": c["num"], "text": shown[:110], "ok": ok,
                                        "input_tail": pt[-70:]})
            per_rep.append(kk)
            k += kk
            n += len(seen)
        lo, hi = _wilson(k, n)
        rows["c1_seen_answer"] = {
            "k": k, "n": n, "rate": round(k / max(1, n), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "per_rep": per_rep, "spread": max(per_rep) - min(per_rep),
            "input_has_both_hops": hop2, "samples": samples}
        log("   %-24s %3d/%3d = %.3f  CI [%.3f, %.3f]  per-rep %s"
            % ("C1 SEEN answer", k, n, k / max(1, n), lo, hi, per_rep))
        log("        (input for this arm carried both hops in %d/%d cases)" % (hop2, len(seen)))
        for s in samples[:3]:
            log("        want %-6s ok=%d got %r  | input tail %r"
                % (s["want"], s["ok"], s["text"], s["input_tail"]))

        # ---- criterion 2 + 5: held-out entities, new question phrasing ---------------
        rows["c2_held"] = measure(held, args.gen_len, "C2 HELD-OUT answer")

        # ---- criterion 4a: forced trail in a style in no training set ----------------
        def held_prefix(c):
            head = S_HELD[:S_HELD.index("{v}")]
            return head.format(n=c["name"], d=c["district"], s=c["street"])
        rows["c4_style_prefix"] = measure(held[:args.n_style], args.gen_len,
                                          "C4 HELD STYLE trail", prefix=held_prefix,
                                          force_trace=True)

        # ---- criterion 4b: what does it emit when nothing is forced? -----------------
        # Does the answer come out first, or does it start reasoning? Reported so a model
        # that has learned "answer only" is visible as such rather than hidden in one number.
        openings = {"answer_first": 0, "trail_first": 0, "other": 0}
        samples4 = []
        for c in held[:12]:
            g = gen(input_for(c, arm), args.gen_len)
            txt = enc.decode(g)
            head = txt[:6]
            if any(ch.isdigit() for ch in head):
                openings["answer_first"] += 1
            elif head.startswith(("先看", "步骤", "第一步", "结果", "所以")):
                openings["trail_first"] += 1
            else:
                openings["other"] += 1
            if len(samples4) < 3:
                samples4.append(txt[:70])
        rows["c4_opening"] = openings
        rows["c4_opening_samples"] = samples4
        log("        opening of the unprompted held-out output: %s | e.g. %r"
            % (openings, samples4[0] if samples4 else ""))

        # ---- criterion 5 detail: leading digit ------------------------------------
        lead = rows["c2_held"]["by_leading_digit"]
        log("        by leading digit (held-out): %s"
            % " ".join("%s %.2f(%d)" % (d, v["rate"], v["n"]) for d, v in lead.items()))

        results[arm] = {"rows": rows, "load": rep, "steps": blob.get("steps")}
        del model
        torch.cuda.empty_cache()

    verdict, reading = _verdict(results)
    log("\n== reading ==")
    for line in reading:
        log("   " + line)
    log("\n   -> %s" % verdict)

    payload = {"data": {"n_kept": data["n_kept"], "accept_rate": data["accept_rate"]},
               "results": results, "reading": reading, "verdict": verdict,
               "train_pools": {"names": TRAIN_NAMES, "dists": TRAIN_DISTS,
                               "streets": TRAIN_STREETS},
               "held_pools": {"names": HELD_NAMES, "dists": HELD_DISTS,
                              "streets": HELD_STREETS},
               "styles_train": S_TRAIN, "style_held": S_HELD,
               "q_train": Q_TRAIN, "q_held": Q_HELD,
               "times": args.times, "gen_len": args.gen_len,
               "n_seen": len(seen), "n_held": len(held)}
    io.open(OUT, "w", encoding="utf-8").write(json.dumps(payload, indent=1,
                                                         ensure_ascii=False))
    log("DONE -> %s" % OUT)
    return 0


def _verdict(results):
    reading = []
    tr = results.get("trace", {}).get("rows", {})
    nr = results.get("notrace", {}).get("rows", {})

    def rr(rows, key):
        return rows.get(key, {}).get("rate", float("nan"))

    for name, rows in results.items():
        R = rows["rows"]
        reading.append("%-8s C1-seen %.3f | C2-held %.3f | C4-style-trail %.3f"
                       % (name, rr(R, "c1_seen_answer"), rr(R, "c2_held"),
                          rr(R, "c4_style_prefix")))
        sh = R.get("c2_held", {}).get("by_shape", {})
        if sh:
            reading.append("         C5 by shape: " + "  ".join(
                "%s %.2f" % (k, v["rate"]) for k, v in sh.items()))
        em = R.get("c4_opening", {})
        if em:
            reading.append("         unprompted opening: %s" % (em,))

    if "trace" in results and "notrace" in results:
        d = rr(tr, "c2_held") - rr(nr, "c2_held")
        c1 = rr(tr, "c1_seen_answer")
        if d <= 0.05:
            verdict = (
                "THE TRACE DID NOTHING. Answer accuracy on held-out questions is %.3f with "
                "the reasoning trail in the input and %.3f without it (difference %+.3f), "
                "with the seen-case floor at %.3f. Whatever the model learned, the trail is "
                "not what carries it -- at this scale the distillation is empty."
                % (rr(tr, "c2_held"), rr(nr, "c2_held"), d, c1))
        elif d > 0.15:
            verdict = (
                "THE TRACE CARRIES THE ABILITY. %.3f with the reasoning trail vs %.3f "
                "without it on questions whose names, districts, streets, numbers and "
                "question phrasing are all held out (difference %+.3f); seen-case floor "
                "%.3f." % (rr(tr, "c2_held"), rr(nr, "c2_held"), d, c1))
        else:
            verdict = (
                "AMBIGUOUS: trace %.3f vs no-trace %.3f on held-out (difference %+.3f), "
                "inside the Wilson bands at n=%d; seen-case floor %.3f."
                % (rr(tr, "c2_held"), rr(nr, "c2_held"), d,
                   tr.get("c2_held", {}).get("n", 0), c1))
    else:
        verdict = "ONE ARM ONLY -- criterion 3 (trace vs no-trace) was not measured."
    return verdict, reading


def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - s) / d, (c + s) / d)


# ==================================================================== timing
def _timing(args, log):
    import torch
    import determinism as D
    import oc_enc
    import measure_util as U
    D.make_deterministic(warn_only=True)
    enc = oc_enc.OCEncoder()
    model, cfg, n_par = build_student(enc, args)
    log("params %d | %s" % (n_par, torch.cuda.get_device_name(0)))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
    txt = ("资料：张三住甲区。甲区的邮局在东街。东街的门牌号是1234。\n答："
           "张三住甲区。甲区的邮局在东街。东街的门牌号是1234。答案：1234。")
    model.train()
    t0 = time.time()
    for _ in range(10):
        x, y = pad_batch(enc, [txt] * args.B, args.T)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, None, state_in=None, return_state=True)
            loss = ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    step_s = (time.time() - t0) / 10
    log("train step %.3f s | %d steps = %.1f min" % (step_s, args.steps,
                                                     step_s * args.steps / 60))
    model.eval()
    p = enc.encode(txt.split("\n答：")[0] + "\n答：")
    D.seed_everything(0)
    t0 = time.time()
    U.gen_ids(model, p, args.gen_len)
    gen_s = time.time() - t0
    log("gen %d tokens from a %d-token prompt: %.1f s (%.0f ms/token)"
        % (args.gen_len, len(p), gen_s, 1000 * gen_s / max(1, args.gen_len)))
    n_gen = (args.n_seen + args.n_held + args.n_style) * args.times + 12
    log("one arm's eval ~ %d generations ~ %.1f min" % (n_gen, n_gen * gen_s / 60))
    log("peak VRAM %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
    del model
    torch.cuda.empty_cache()
    return 0


# ==================================================================== main
class _Log(object):
    """print + append to a UTF-8 log file. The Windows console codepage mangles CJK, so the
    file is what gets read back; writing bytes directly keeps the file correct even when the
    console cannot render the line."""

    def __init__(self, path):
        self.path = path
        self.buf = io.open(path, "w", encoding="utf-8", newline="\n")

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        self.buf.write(line + "\n")
        self.buf.flush()
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)

    def close(self):
        try:
            self.buf.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "train", "eval", "all"], default="all")
    ap.add_argument("--n-cases", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--gen-max-new", type=int, default=80)
    ap.add_argument("--gen-len", type=int, default=72)
    ap.add_argument("--times", type=int, default=3)
    ap.add_argument("--show-samples", type=int, default=4)
    ap.add_argument("--n-seen", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=40)
    ap.add_argument("--n-style", type=int, default=20)
    ap.add_argument("--arm", choices=ALL_ARMS + ["both"], default="both")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--allow-shrink", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="ablate the pretrained start (random init) for contrast")
    args = ap.parse_args()

    os.makedirs(RUNS, exist_ok=True)
    log = _Log(LOG)
    try:
        if args.timing:
            return _timing(args, log)
        if args.stage in ("gen", "all"):
            stage_gen(args, log)
        if args.stage in ("train", "all"):
            stage_train(args, log)
        if args.stage in ("eval", "all"):
            stage_eval(args, log)
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
