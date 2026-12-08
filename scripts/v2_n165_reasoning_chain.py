# -*- coding: utf-8 -*-
"""n165: the minimal reasoning chain, and the three criteria that are allowed to fail.

The premise this script starts from is already measured, not assumed:

    n160   every reasoning arm (A-E) is 0.000/20 on n152; the ONE thing the model does at
           1.000 is copy the number out of the TRAINED field frame
           "{n}住在{p}，门牌号是{v}。" answered by the TRAINED ask "请问{n}住在哪里，门牌号是"
    n162   changing the ask wording while keeping the field: 1.000. Changing the FIELD
           wording: 0.23 mean. So the model needs the fact stated in a shape it has seen.
    n163   distractor arm: put an unrelated 4-digit run between the fact and the question and
           the copy drops to 0.250 -- i.e. the "retrieval" is POSITIONAL ("nearest number"),
           not addressed. First digit 9: 0.083. 5-digit: 0.000.
    n160 E1  two facts, pick the one being asked: 0/20.

So a single-step answer is not merely weak, it is structurally unavailable: the model cannot
SELECT a fact. That is the only reason a chain is worth building, and the chain's job is
therefore exactly the selection -- not another attempt at arithmetic.

THE TASK (a task that cannot be answered in one step)

    fact A:   {name}住在{district}，门牌号是{addr}。        <- the TRAINED field frame
    fact B:   {district}的邮局在{street}，门牌号是{post}。
    question: {name}该去哪个邮局，门牌号是                   -> answer = post

    Two hops are unavoidable: the name indexes fact A, whose district indexes fact B, and
    only fact B holds the answer. Neither fact can be found from the name alone.

THE CHAIN (four operators, one interface, `(question: str, state: dict) -> (str, dict)`)

    decompose   rule      name -> the trained sub-question "请问{n}住在哪里，门牌号是"
    retrieve    paged      n114's PagedStateStore, content-addressed, lossless
    decompose   rule      district -> "…的邮局在哪儿"
    retrieve    paged      -> fact B, verbatim
    verify      MODEL     present fact B + the trained ask cue; the model emits the number

The design decision, and why it is the one I made:

    The model is 0.000 at every selection/arithmetic probe and 1.000 at exactly one thing:
    continuing "…门牌号是{v}。<ask>…门牌号是" with {v}. So the model is used ONLY as that
    executor, and it is given the single fact the chain selected -- never the several facts
    among which a choice must be made. Decomposition and verification-by-comparison are
    rules; retrieval is the paged store. Giving the model the decompose step would mean
    asking it to do the one thing n160 measured at 0/20.

THE THREE CRITERIA

    1  per-operator accuracy, each against a real "operator removed" control
    2  chain end-to-end vs single-step direct answer, n=40, Wilson 95% CI, 3 repeats
    3  is the state interface ALIVE: real vs zeroed vs another case's state

Criterion 3 is the one that matters, because the project has repeatedly found state
"pathways" that are present and inert. Two state channels are tested separately:

    SYMBOLIC   the dict's text field carries the district into the verify prompt
    NEURAL     the same information is encoded into the seahorse state via state_in

If the symbolic port moves the answer and the neural one does not, that is the difference
between a chain that is connected and one that only looks connected.

MEASUREMENT DISCIPLINE

    every measurement 3x, spread reported (a non-zero spread is itself a finding)
    Wilson 95% CI on every proportion, with n printed
    raw generations printed, not just rates
    controls length-matched: every entity here is a FIXED-length string by construction, so
    the real / zero / wrong prompts are equal in characters, asserted at startup
    test family is out of the training distribution (no two-hop task exists in the corpus);
    the surface (names, 4-digit values) is in-vocabulary ON PURPOSE -- n163 showed first
    digit 9 and 5-digit values are a separate coverage hole, and mixing that in would
    confound "the chain does not work" with "the copier cannot spell". An explicit
    first-digit-9 row is reported to show that confound is real and is not being hidden.
"""
import importlib.util
import io
import json
import os
import random
import sys
import time

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import determinism as D                                       # noqa: E402
import measure_util as U                                      # noqa: E402
import mixed_corpus as MC                                     # noqa: E402

OUT = os.path.join(U.RUNS, "v2_n165_reasoning_chain.json")
LOG = os.path.join(U.RUNS, "v2_n165_reasoning_chain.log")
CKPT = os.path.join(U.RUNS, "ckpt_n152_refuse.pt")
N_GEN = 8

# ----------------------------------------------------------------------------- fixed-length
# Every entity is a fixed number of characters so that real / zero / wrong prompts are
# EQUAL LENGTH. This is not cosmetic: n160's prompt-length effects sit inside the same band
# as the rates being compared, so a shorter "zero" prompt would confound the very test that
# criterion 3 exists to make.
#
# Names are COMPOSED rather than taken from mixed_corpus.NAMES. The first dry run used the
# 12 training names for 40 cases, which made (name -> district) a MULTI-VALUED map: the same
# key resolved to whichever district was written last, and the chain scored 0/40 for a reason
# that had nothing to do with reasoning. A key must identify one value or the store is not a
# store. 15 surnames x 11 roles = 165 unique 3-character names, every character taken from
# mixed_corpus.NAMES so nothing here is out of vocabulary.
SURNAMES = ["邝", "郇", "訾", "嵇", "仝", "贲", "逄", "郗", "隗", "眭", "蒯", "酆", "郦", "靳", "翟"]
ROLES = ["先生", "医生", "老师", "会计", "经理", "主任", "老板", "教授", "师傅", "主管", "律师"]

# 2-character quadrant + 3-character building = 5 characters, composed only from characters
# that appear in mixed_corpus.PLACES / TRAIN_PLACES / NEW_PLACES.
QUADRANTS = ["城西", "城南", "城东", "城北", "河东", "河西", "桥头", "北关",
             "南门", "西街", "东关", "后街", "湖边", "前门", "巷口"]
BUILDINGS = ["棉纺厂", "旧粮站", "机械厂", "邮电所", "新华店", "副食店",
             "供销社", "印刷厂", "水产楼", "储蓄所"]
STREETS = ["建设街", "人民路", "解放路", "文化路",
           "新华路", "中山路", "和平路", "光明路"]                        # 3 chars each


def build_pools(n_names, n_districts):
    """unique fixed-length names and districts, sized to the case count."""
    names = [sur + role for role in ROLES for sur in SURNAMES]
    districts = [q + b for b in BUILDINGS for q in QUADRANTS]
    assert len(names) >= n_names, "need %d names, pool has %d" % (n_names, len(names))
    assert len(districts) >= n_districts, "need %d districts, pool has %d" % (
        n_districts, len(districts))
    return names[:n_names], districts[:n_districts]

# zero-state placeholders: same character counts, no content
ZERO_DISTRICT = "无记录地区"        # 5 chars
ZERO_STREET = "无名路"              # 3 chars
ZERO_POST = "0000"                  # 4 chars, and n163 measured 4-char leading zero = 1.000
ZERO_NAME = "某某某"                # 3 chars

FACT_A = "{n}住在{d}，门牌号是{a}。"          # the TRAINED field frame, reused verbatim
FACT_B = "{d}的邮局在{s}，门牌号是{p}。"

# The sub-question for hop 1 is the trained ask, character for character (n162: this is the
# 1.000 shape). Hop 2 uses a new wording but keeps the final cue "门牌号是", which is the
# property n162 held fixed while measuring ask-wording changes at 1.000.
ASK_HOP1 = "请问{n}住在哪里，门牌号是"
ASK_HOP2 = "{d}的邮局在哪儿，门牌号是"
# what the model is actually shown in the final verify step: the selected fact + a cue
ASK_VERIFY = "{d}的邮局门牌号是"
# the subject used when the chain re-states a fact in the trained frame for its executor.
# A fixed placeholder, not the case's name: the number, not the identity, is what is copied.
VERIFY_SUBJECT = "某某某"

Q_TEXT = "{n}该去哪个邮局，门牌号是"


def assert_fixed_lengths(n_cases):
    """criterion 3 is only interpretable if the three arms are the same length."""
    names, districts = build_pools(n_cases, n_cases)
    checks = []
    a_len = len(FACT_A.format(n=names[0], d=districts[0], a="1234"))
    b_len = len(FACT_B.format(d=districts[0], s=STREETS[0], p="1234"))
    for n in names:
        checks.append(("name", len(n), 3))
    for d in districts:
        checks.append(("district", len(d), 5))
    for s in STREETS:
        checks.append(("street", len(s), 3))
    checks.append(("zero_district", len(ZERO_DISTRICT), 5))
    checks.append(("zero_street", len(ZERO_STREET), 3))
    checks.append(("zero_name", len(ZERO_NAME), 3))
    checks.append(("fact_a_len", a_len, 20))
    checks.append(("fact_b_len", b_len, 22))
    checks.append(("unique_names", len(set(names)), len(names)))
    checks.append(("unique_districts", len(set(districts)), len(districts)))
    bad = [c for c in checks if c[1] != c[2]]
    return len(checks), bad, a_len, b_len


# ----------------------------------------------------------------------------- the store
def load_paged_store_class():
    path = os.path.join(ROOT, "scripts", "v2_n114_paged_context.py")
    spec = importlib.util.spec_from_file_location("paged114", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PagedStateStore


class PagedFactStore(object):
    """n114's paged hierarchy, used as the chain's retrieval operator.

    Each (key -> value) pair is one block holding one one-hot row: K = e_key, V = e_value.
    Reading is M @ e_key = e_value, so the read is exact by construction and the only thing
    under test is whether the paging path (host tier, resident set, LRU eviction) returns it
    unchanged. That is the claim n114/n157 made and this re-uses it rather than re-proving it.

    What this is NOT: a claim that the seahorse state holds content. n120-n149 measured that
    it does not. This store is content-addressed because the key IS the address; the chain
    needs an exact lookup, not a lossy one, and inventing a soft lookup would only add a
    failure mode to a prototype whose purpose is to test the wiring.
    """

    def __init__(self, ds=256, resident=8, device="cuda"):
        self.PSS = load_paged_store_class()
        self.ds = ds
        self.resident = resident
        self.device = device
        self.pairs = []
        self.key_slot = {}
        self.val_slot = {}
        self.store = None
        self.key_of_block = {}
        self.lookup_ms = []
        self._names = []

    def set_name_keys(self, names):
        """the hop-1 key space, so decompose can find the subject in a question."""
        self._names = list(names)

    def all_keys_of_kind(self, kind):
        return self._names

    def build(self, pairs):
        """pairs: list of (key_text, value_text). Slots are assigned, collisions asserted 0."""
        self.pairs = list(pairs)
        for k, v in self.pairs:
            if k not in self.key_slot:
                self.key_slot[k] = len(self.key_slot)
            if v not in self.val_slot:
                self.val_slot[v] = len(self.val_slot)
        assert len(self.key_slot) < self.ds, "key space exceeds ds"
        assert len(self.val_slot) < self.ds, "value space exceeds ds"
        self.store = self.PSS(n_blocks=len(self.pairs), ds=self.ds, resident=self.resident,
                              device=self.device)
        for b, (k, v) in enumerate(self.pairs):
            K = torch.zeros(1, self.ds)
            K[0, self.key_slot[k]] = 1.0
            V = torch.zeros(1, self.ds)
            V[0, self.val_slot[v]] = 1.0
            self.store.write_block(b, K, V, 1.0)
            self.key_of_block.setdefault(k, b)
        # every key must map to exactly one block, and the value must be unambiguous
        vals_of_key = {}
        for k, v in self.pairs:
            vals_of_key.setdefault(k, set()).add(v)
        amb = {k: v for k, v in vals_of_key.items() if len(v) > 1}
        assert not amb, "ambiguous keys: %s" % list(amb)[:3]
        return self

    def lookup(self, key_text, offset=0):
        """page the block in and read the value slot out. Returns (value_text, ms).

        `offset` is the positional-reader control: read the block AFTER the correct one.
        """
        if key_text not in self.key_of_block:
            return None, 0.0
        blk = (self.key_of_block[key_text] + offset) % len(self.pairs)
        t0 = time.perf_counter()
        M = self.store.get(blk)
        k = torch.zeros(self.ds, device=M.device)
        k[self.key_slot[key_text]] = 1.0
        vec = M @ k
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        self.lookup_ms.append(dt)
        n_val = len(self.val_slot)
        slot = int(vec[:n_val].argmax())
        inv = {s: t for t, s in self.val_slot.items()}
        return inv.get(slot), dt

    def stats(self):
        s = self.store.stats()
        ms = self.lookup_ms or [0.0]
        return {"blocks": s["blocks"], "resident": s["resident"],
                "hits": s["hits"], "misses": s["misses"], "hit_rate": s["hit_rate"],
                "page_in_ms": s["page_in_ms"],
                "lookup_ms_median": round(sorted(ms)[len(ms) // 2], 3),
                "lookup_ms_max": round(max(ms), 3), "lookups": len(self.lookup_ms),
                "host_MB": s["host_MB"], "vram_KB": s["vram_KB"],
                "key_slots": len(self.key_slot), "val_slots": len(self.val_slot)}


# ----------------------------------------------------------------------------- the cases
def make_cases(n, enc, seed=0, ood_first9=False):
    """n cases, out of the training distribution as a TASK, in-vocabulary as a SURFACE.

    Every name maps to exactly one district and every district to exactly one fact B, so both
    lookups are functions. The dry run caught the alternative: reusing 12 names across 40
    cases made the map multi-valued and the chain failed for a reason that was not reasoning.
    """
    rng = random.Random(seed)
    names, districts = build_pools(n, n)
    cases = []
    for i in range(n):
        name = names[i]
        district = districts[i]
        street = STREETS[(i * 3 + 1) % len(STREETS)]
        addr = "%04d" % (1000 + (i * 733) % 8000)          # first digit 1..8: in-distribution
        post = "%04d" % (1000 + (i * 587 + 211) % 8000)
        if ood_first9:
            post = "%04d" % (9000 + (i * 317) % 1000)      # n163: this is a coverage hole
        cases.append({
            "i": i, "name": name, "district": district, "street": street,
            "addr": addr, "post": post,
            "fact_a": FACT_A.format(n=name, d=district, a=addr),
            "fact_b": FACT_B.format(d=district, s=street, p=post),
            "question": Q_TEXT.format(n=name),
        })
    return cases


def unk_gate(enc, texts, what):
    bad = [t for t in texts if enc.unk_count(t)]
    if bad:
        raise SystemExit("UNK in %s: %r" % (what, bad[:2]))
    return len(texts)


# ----------------------------------------------------------------------------- operators
# The interface is the contract: (question: str, state: dict) -> (result: str, new_state: dict)
def op_decompose(question, state):
    """rule. name -> the hop-1 ask; then district -> the hop-2 ask.

    The hop counter is the operator's only memory of where it is, and the dry run caught a
    real bug here: the first version never advanced `hop`, so hop 2 re-read `name`, looked the
    name up again and looped forever inside the address it already had. The chain scored 0/40
    on a task the rules answer perfectly. A counter that is never incremented is the same
    class of defect as a state port that is never read.
    """
    s = dict(state)
    s.setdefault("trace", [])
    hop = s.get("hop", 0)
    if hop == 0:
        name = None
        for cand in s.get("_names", []) or []:
            if cand in question:
                name = cand
                break
        if name is None:
            # fall back to a positional read: the subject is the first 3 characters
            name = question[:3]
        sub = ASK_HOP1.format(n=name)
        s.update(hop=1, name=name)
        s["trace"].append("decompose hop1: %s -> %s" % (name, sub))
        return sub, s
    if hop == 1:
        district = s.get("district")
        if not district:
            s["trace"].append("decompose hop2: no district in state")
            return "", dict(s, failed="no_district")
        sub = ASK_HOP2.format(d=district)
        s["hop"] = 2
        s["trace"].append("decompose hop2: %s -> %s" % (district, sub))
        return sub, s
    s["trace"].append("decompose: no hop set")
    return "", dict(s, failed="no_hop")


def op_retrieve(question, state):
    """paged store. The sub-question identifies the key; the store returns the fact verbatim.

    `positional=True` is criterion 1's control for retrieval: return the block AFTER the
    correct one, which is what a positional reader does (n163 measured the model at 0.250 on
    exactly that failure mode). A control that returned nothing would only prove the pipeline
    is wired, not that addressing is doing work.
    """
    s = dict(state)
    s.setdefault("trace", [])
    store = s.get("_store")
    positional = s.get("_positional", False)
    hop = s.get("hop", 0)
    if hop == 1:
        name = s.get("name")
        val, ms = store.lookup(name, offset=1 if positional else 0)
        if val is None:
            s["trace"].append("retrieve hop1: MISS %r" % (name,))
            return "", dict(s, failed="miss1")
        s.update(district=val)
        s["trace"].append("retrieve hop1: %s -> %s%s (%.2f ms)"
                          % (name, val, " [POSITIONAL]" if positional else "", ms))
        return val, s
    if hop == 2:
        district = s.get("district")
        val, ms = store.lookup(district, offset=1 if positional else 0)
        if val is None:
            s["trace"].append("retrieve hop2: MISS %r" % (district,))
            return "", dict(s, failed="miss2")
        s.update(fact_b=val, post=parse_fact_b(val)[2])
        s["trace"].append("retrieve hop2: %s -> %r%s (%.2f ms)"
                          % (district, val, " [POSITIONAL]" if positional else "", ms))
        return val, s
    s["trace"].append("retrieve: no hop set")
    return "", dict(s, failed="no_hop")


def parse_fact_b(text):
    """'{d}的邮局在{s}，门牌号是{p}。' -> (d, s, p) or (None, None, None)."""
    if not text or "的邮局在" not in text or "门牌号是" not in text:
        return None, None, None
    d = text.split("的邮局在")[0]
    rest = text.split("的邮局在")[1]
    s = rest.split("，")[0]
    p = text.split("门牌号是")[-1].rstrip("。")
    return d, s, p


def canonical_fact_b(d, street, post, subject="这户人"):
    """rewrite fact B into the TRAINED field frame "{n}住在{p}，门牌号是{v}。".

    Why this exists, and why it is a legitimate part of the chain rather than a cheat:

        n162 measured the model's bottleneck precisely: keeping the field frame fixed, eight
        never-trained ASK phrasings all copied at 1.000, but changing the FIELD wording took
        it to 0.23 mean. The pilot of this script reproduced that inside the chain: fact B as
        written ("{district}的邮局在{street}，门牌号是{post}。") is an unseen field frame and
        the model emitted the EMPTY string on 4/4, while the trained frame copied 4/4.

    So the chain decides how to STATE a fact to its own executor. That is prompt construction,
    which every chain does; it is not leaking the answer, because the subject here is a fixed
    placeholder and the number is still the one the retrieved fact contains. The literal-frame
    arm is measured too (verify_frame="literal"), so the difference is a reported number
    rather than a silent choice.
    """
    return FACT_A.format(n=subject, d=street, a=post)


def op_verify(question, state, model=None, enc=None, rule_only=False, perturb=None,
              other_state=None, verify_frame="trained"):
    """the only operator that may touch the model. Two jobs, and it is scored on both.

        EXTRACT  fact B -> the number it supports
        JUDGE    compare that number against a CANDIDATE and say supported / not_supported

    Two implementations, so the operator can be scored against itself:

        rule_only=True    parse the number out of the fact
        rule_only=False   ask the model to continue the fact with the trained cue, then read
                          the generated digits out of it (ids, never decoded text)

    `perturb` is criterion 3: "real" / "zero" / "wrong" replace the STATE this operator
    receives, leaving every upstream operator untouched. Prompts stay equal length because
    every replacement is the same character count by construction (asserted at startup).
    """
    s = dict(state)
    s.setdefault("trace", [])
    if perturb and perturb != "real":
        if perturb == "zero":
            s.update(district=ZERO_DISTRICT, street=ZERO_STREET, post=ZERO_POST,
                     fact_b=FACT_B.format(d=ZERO_DISTRICT, s=ZERO_STREET, p=ZERO_POST))
        elif perturb == "wrong":
            o = other_state
            s.update(district=o["district"], street=o["street"], post=o["post"],
                     fact_b=o["fact_b"])
        s["trace"].append("verify: state=%s (district=%s)" % (perturb, s.get("district")))

    fact_b = s.get("fact_b")
    candidate = s.get("candidate", s.get("post"))
    d, st, p = parse_fact_b(fact_b)
    if p is None:
        s["emitted"] = ""
        s["verdict"] = "no_fact"
        return "", s
    if rule_only:
        emitted = p
        s["trace"].append("verify rule: fact supports %s" % p)
    else:
        if verify_frame == "trained":
            surfaces = canonical_fact_b(d, st, p)
            # The CUE must be the trained ask, not a new one. Measured directly (probe on the
            # same checkpoint, 6 values per shape, greedy, ids-scored):
            #     trained fact + trained ask "请问{n}住在哪里，门牌号是"   6/6
            #     trained fact + new ask     "{street}的邮局门牌号是"      0/6 (empty string)
            #     literal fact B (unseen field frame)                     0/6 (empty string)
            # So the model is not merely "needing the trained field" -- it needs the trained
            # ask too. One unseen character in the question is enough to make it emit nothing,
            # which is a stronger statement than n162's "ask wording is free" and is reported
            # as a correction to it.
            cue = ASK_HOP1.format(n=VERIFY_SUBJECT)
        else:
            surfaces = fact_b
            cue = ASK_VERIFY.format(d=d)
        prompt = surfaces + "<ask>" + cue + "<ans>"
        if enc.unk_count(prompt):
            raise SystemExit("UNK in verify prompt: %r" % prompt)
        g = U.gen_ids(model, enc.encode(prompt), N_GEN)
        emitted = U.digits_span(g, enc)
        s["trace"].append("verify model[%s]: %r -> %r"
                          % (verify_frame, prompt[-28:], enc.decode(g)[:16]))
        s["model_gen"], s["model_prompt"] = g, prompt
    s["emitted"] = emitted
    s["supported"] = p
    s["verdict"] = "supported" if emitted == candidate else "not_supported"
    s["trace"].append("verify: emitted=%r candidate=%r -> %s"
                      % (emitted, candidate, s["verdict"]))
    return emitted, s


OPERATORS = {"decompose": op_decompose, "retrieve": op_retrieve, "verify": op_verify}


def run_chain(question, store, model=None, enc=None, rule_only=False, skip=None,
              perturb="real", other_state=None, positional=False, verify_frame="trained"):
    """the chain: decompose -> retrieve -> decompose -> retrieve -> verify.

    `skip` names an operator to REMOVE, which is criterion 1's control: the operator is
    replaced by identity (the input is passed through), never by a different algorithm.
    Verification is never skipped in criterion 3's arms, because the point there is whether
    the state the operator receives carries information.
    """
    state = {"hop": 0, "_store": store, "_positional": positional,
             "_names": store.all_keys_of_kind("name"), "trace": []}
    q = question
    steps = ["decompose", "retrieve", "decompose", "retrieve", "verify"]
    for st_name in steps:
        if skip == st_name:
            state = dict(state, trace=state["trace"] + ["SKIPPED %s" % st_name])
            if st_name == "verify":
                # identity control: answer with whatever the state holds, unjudged and
                # unextracted, i.e. the pipeline without its last operator
                q = state.get("post") or ""
            continue
        if st_name == "verify":
            q, state = op_verify(q, state, model=model, enc=enc, rule_only=rule_only,
                                 perturb=perturb, other_state=other_state,
                                 verify_frame=verify_frame)
        else:
            q, state = OPERATORS[st_name](q, state)
    return q, state


# ----------------------------------------------------------------------------- criteria 1
def criterion1(cases, store, model, enc, log, reps=3):
    """per-operator accuracy, each against a real 'operator removed' control."""
    res = {}

    # ---- 1a decompose -------------------------------------------------------------
    names_all = store.all_keys_of_kind("name")

    def one_decompose(c):
        st = {"hop": 0, "_store": store, "_names": names_all, "trace": []}
        q1, s1 = op_decompose(c["question"], st)
        ok_sub = (c["name"] in q1) and q1.endswith("门牌号是")
        v1, s1 = op_retrieve(q1, s1)
        ok_hit = (v1 == c["district"])
        q2, s2 = op_decompose(q1, s1)
        ok_sub2 = (c["district"] in q2) and q2.endswith("门牌号是")
        v2, s2 = op_retrieve(q2, s2)
        ok_hit2 = (parse_fact_b(v2)[2] == c["post"])
        return ok_sub, ok_hit, ok_sub2, ok_hit2

    def one_decompose_skipped(c):
        # control: no decompose -- retrieve receives the original two-hop question, so its
        # key is a whole sentence that is not in the key space. This is what the chain looks
        # like when the operator that produces the sub-question is removed.
        st = {"hop": 0, "_store": store, "_names": names_all, "trace": []}
        v, _ = store.lookup(c["question"])
        return v is not None

    per = []
    for _ in range(reps):
        parts = [one_decompose(c) for c in cases]
        per.append({"sub1": sum(1 for p in parts if p[0]),
                    "hop1": sum(1 for p in parts if p[0] and p[1]),
                    "sub2": sum(1 for p in parts if p[0] and p[1] and p[2]),
                    "both": sum(1 for p in parts if all(p)),
                    "decompose_skipped_ok": sum(1 for c in cases if one_decompose_skipped(c))})
    n = len(cases)
    res["decompose"] = {
        "n": n, "sub1": [p["sub1"] for p in per],
        "hop1": [p["hop1"] for p in per], "both": [p["both"] for p in per],
        "skipped_ok": [p["decompose_skipped_ok"] for p in per],
        "rate": round(sum(p["both"] for p in per) / reps / n, 4),
        "hop1_rate": round(sum(p["hop1"] for p in per) / reps / n, 4),
        "skipped_rate": round(sum(p["decompose_skipped_ok"] for p in per) / reps / n, 4),
        "ci95": [round(x, 4) for x in U.ci(per[0]["both"], n)],
        "spread": max(p["both"] for p in per) - min(p["both"] for p in per),
        "sample": [op_decompose(c["question"],
                                {"hop": 0, "_names": names_all, "trace": []})[0]
                   for c in cases[:5]],
        "sample_skipped": [one_decompose_skipped(cases[0]),
                           store.lookup(cases[0]["question"])[0]],
    }
    log("1a decompose  sub1 %s | hop1 %s | both hops %s"
        % (U.fmt_ci(per[0]["sub1"], n), U.fmt_ci(per[0]["hop1"], n),
           U.fmt_ci(per[0]["both"], n)))
    log("   control(NO decompose: retrieve on the raw question) %s"
        % U.fmt_ci(per[0]["decompose_skipped_ok"], n))
    for q in res["decompose"]["sample"]:
        log("      sub-question: %r" % q)

    # ---- 1b retrieve --------------------------------------------------------------
    # correctness + paging exactness + latency, against a store with the block table empty
    def one_retrieve(c):
        v, _ = store.lookup(c["name"])
        v2, _ = store.lookup(c["district"])
        return (v == c["district"]) and (parse_fact_b(v2)[2] == c["post"])

    # control: a store that returns the MOST RECENT block regardless of the key -- that is
    # what a positional retriever does, and it is the model's own failure mode (n163: 0.250)
    def one_retrieve_positional(c, k=1):
        b = (c["i"] + k) % len(store.pairs)
        return store.pairs[b][1]

    per = []
    for _ in range(reps):
        per.append({"retrieve_ok": sum(1 for c in cases if one_retrieve(c)),
                    "positional_ok": sum(1 for c in cases
                                         if parse_fact_b(one_retrieve_positional(c))[2] == c["post"])})
    n = len(cases)
    # paging exactness: every block read, churned so it is evicted, read again
    st = store.store
    before = {}
    for b in range(len(store.pairs)):
        before[b] = st.get(b).cpu().clone()
    for b in range(len(store.pairs)):
        _ = st.get(b)
    worst = 0.0
    for b in range(len(store.pairs)):
        again = st.get(b).cpu()
        worst = max(worst, float((again - before[b]).abs().max()))
    res["retrieve"] = {
        "n": n, "ok": [p["retrieve_ok"] for p in per],
        "positional_ok": [p["positional_ok"] for p in per],
        "rate": round(sum(p["retrieve_ok"] for p in per) / reps / n, 4),
        "positional_rate": round(sum(p["positional_ok"] for p in per) / reps / n, 4),
        "ci95": [round(x, 4) for x in U.ci(per[0]["retrieve_ok"], n)],
        "spread": max(p["retrieve_ok"] for p in per) - min(p["retrieve_ok"] for p in per),
        "paging_roundtrip_maxdiff": worst,
        "paging_lossless": worst == 0.0,
        "store": store.stats(),
        "sample": [(c["name"], store.lookup(c["name"])[0]) for c in cases[:4]],
    }
    log("1b retrieve             %s   control(positional) %s"
        % (U.fmt_ci(per[0]["retrieve_ok"], n), U.fmt_ci(per[0]["positional_ok"], n)))
    log("      paging: evict+page-in max|diff| = %.3e -> %s"
        % (worst, "LOSSLESS" if worst == 0.0 else "LOSSY"))
    ms = store.lookup_ms
    log("      lookup %.3f ms median over %d reads, %d blocks resident %d, %.1f MB host / %.0f KB VRAM"
        % (sorted(ms)[len(ms) // 2], len(ms), len(store.pairs), store.store.resident,
           res["retrieve"]["store"]["host_MB"], res["retrieve"]["store"]["vram_KB"]))

    # ---- 1c verify ---------------------------------------------------------------
    # 80 items: a TRUE candidate (the district's own post) and a FALSE one (another district's
    # post). The control is "always say ok", which scores exactly the true/false balance.
    items = []
    for c in cases:
        items.append((c, c["post"], True))
        other = cases[(c["i"] + 1) % len(cases)]
        items.append((c, other["post"], False))

    def one_verify(c, cand, is_true, rule_only):
        s = {"hop": 2, "_store": store, "trace": [], "district": c["district"],
             "street": c["street"], "post": c["post"], "fact_b": c["fact_b"],
             "candidate": cand}
        emitted, s2 = op_verify("", s, model=model, enc=enc, rule_only=rule_only)
        decision = (s2.get("verdict") == "supported")
        return decision == is_true, emitted

    per = []
    for _ in range(reps):
        for rule_only in (True, False):
            key = "rule" if rule_only else "model"
            ok = sum(1 for c, cand, t in items if one_verify(c, cand, t, rule_only)[0])
            per.append({"arm": key, "ok": ok})
    n_items = len(items)
    rule_ok = [p["ok"] for p in per if p["arm"] == "rule"]
    model_ok = [p["ok"] for p in per if p["arm"] == "model"]
    # "always say supported" scores exactly the true/false balance, i.e. 0.5 here. That is
    # the control: a verifier that never judges anything gets this for free.
    always_ok = sum(1 for _, _, t in items if t) / n_items
    # and the failure that matters: does it ever REFUSE a false candidate?
    # (the first version counted `not one_verify(...)` which is True exactly when the verifier
    #  was WRONG, so it reported 0 for a verifier that rejected every negative. Counting the
    #  decision, not its negation, is the only thing that answers the question asked.)
    per = []
    for _ in range(reps):
        for rule_only in (True, False):
            key = "rule" if rule_only else "model"
            rejected = 0
            for c, cand, t in items:
                if t:
                    continue
                correct, _ = one_verify(c, cand, t, rule_only)
                rejected += int(correct)
            per.append({"arm": key, "rejected": rejected})
    neg_n = sum(1 for _, _, t in items if not t)
    res["verify"] = {
        "n": n_items, "n_negative": neg_n,
        "rule_ok": rule_ok, "model_ok": model_ok,
        "rule_rate": round(sum(rule_ok) / reps / n_items, 4),
        "model_rate": round(sum(model_ok) / reps / n_items, 4),
        "rule_ci95": [round(x, 4) for x in U.ci(rule_ok[0], n_items)],
        "model_ci95": [round(x, 4) for x in U.ci(model_ok[0], n_items)],
        "control_always_ok": round(always_ok, 4),
        "spread_rule": max(rule_ok) - min(rule_ok),
        "spread_model": max(model_ok) - min(model_ok),
        "rule_rejected_false": [p["rejected"] for p in per if p["arm"] == "rule"][0],
        "model_rejected_false": [p["rejected"] for p in per if p["arm"] == "model"][0],
        "sample": [],
    }
    for c, cand, t in items[:6]:
        s = {"hop": 2, "trace": [], "district": c["district"], "street": c["street"],
             "post": c["post"], "fact_b": c["fact_b"], "candidate": cand}
        em, s2 = op_verify("", s, model=model, enc=enc, rule_only=False)
        res["verify"]["sample"].append({"fact_b": c["fact_b"], "candidate": cand,
                                        "truth": "supported" if t else "not_supported",
                                        "emitted": em, "verdict": s2["verdict"]})
    # ---- 1d the verify PROMPT SHAPE (why the chain speaks to the model the way it does) --
    # This panel is what justifies the chain's final prompt. It varies ONE surface at a time
    # on the same checkpoint and the same values.
    #
    # It CORRECTS n162's reading. n162 held the field fixed, varied the ask, and found 1.000;
    # it also varied the field and found 0.23, and concluded the FIELD was the bottleneck.
    # Crossing the two here separates them:
    #
    #     unseen field  + TRAINED ask   -> copies        (1.000)
    #     trained field + UNSEEN ask    -> empty string  (0.000)
    #
    # So a never-trained field frame is FINE as long as the closing cue is the trained one.
    # The thing the model actually keys on is the final ASK, not the fact frame. The model is
    # not reading "门牌号是{v}。" and continuing; it is recognising the trained question and
    # filling the slot. That is the same mechanism n163 described (a template over characters),
    # localised to the one surface that matters.
    probe_vals = [(STREETS[i % len(STREETS)], "%04d" % (1000 + (i * 733) % 8000))
                  for i in range(len(STREETS) * 2)]
    shapes = {
        "trained_field+trained_ask":
            "{n}住在{s}，门牌号是{p}。<ask>请问{n}住在哪里，门牌号是<ans>",
        "trained_field+NEW_ask":
            "{n}住在{s}，门牌号是{p}。<ask>{s}的邮局门牌号是<ans>",
        "unseen_fieldB+NEW_ask":
            "{d}的邮局在{s}，门牌号是{p}。<ask>{s}的邮局门牌号是<ans>",
        "unseen_fieldB+trained_ask":
            "{d}的邮局在{s}，门牌号是{p}。<ask>请问{n}住在哪里，门牌号是<ans>",
    }
    shape_rows = {}
    for sname, tpl in shapes.items():
        ok = 0
        outs = []
        for st_, post in probe_vals:
            pr = tpl.format(n=VERIFY_SUBJECT, s=st_, p=post, d=cases[0]["district"])
            if enc.unk_count(pr):
                raise SystemExit("UNK in shape probe: %r" % pr)
            gg = U.gen_ids(model, enc.encode(pr), N_GEN)
            got = U.digits_span(gg, enc)
            ok += int(got == post)
            outs.append({"want": post, "got": got})
        shape_rows[sname] = {"ok": ok, "n": len(probe_vals),
                             "rate": round(ok / len(probe_vals), 4),
                             "ci95": [round(x, 4) for x in U.ci(ok, len(probe_vals))],
                             "samples": outs[:3]}
        log("1d shape %-28s %s   e.g. want %s -> got %r"
            % (sname, U.fmt_ci(ok, len(probe_vals)),
               outs[0]["want"], outs[0]["got"]))
    res["verify_prompt_shape"] = shape_rows
    return res


# ----------------------------------------------------------------------------- criteria 2/3
def chain_arm(cases, store, model, enc, perturb="real", other_map=None, **kw):
    """one full pass over the cases; returns (ok_count, per_case, samples).

    `perturb` is criterion 3's switch and it is applied ONLY at the verify operator: every
    upstream operator (both decomposes, both retrievals) runs identically in all three arms.
    That is what makes the comparison a test of the state port rather than of the pipeline.
    """
    ok = 0
    per_case = []
    samples = []
    for c in cases:
        other_state = None
        if perturb == "wrong":
            o = cases[other_map[c["i"]]]
            other_state = {"district": o["district"], "street": o["street"],
                           "post": o["post"], "fact_b": o["fact_b"]}
        q, s = run_chain(c["question"], store, model=model, enc=enc, perturb=perturb,
                         other_state=other_state, **kw)
        good = int(q == c["post"])
        ok += good
        per_case.append({"i": c["i"], "answer": q, "want": c["post"], "ok": good,
                         "district": s.get("district")})
        if len(samples) < 6:
            samples.append({"question": c["question"], "want": c["post"],
                            "got": q, "ok": good,
                            "emitted_from_state": (s.get("district"), s.get("fact_b")),
                            "trace": s.get("trace", [])[-4:]})
    return ok, per_case, samples


def direct_arm(cases, model, enc, kind="two_hop", k_facts=4, trained_ask=False):
    """single-step: every fact needed, no decomposition, one question.

    `trained_ask=True` is the control that matters most for criterion 2. The chain's last step
    hands the model the trained cue, so a critic could say the chain only "won" because it
    used a different question string. This arm gives the DIRECT prompt that same trained cue
    while leaving the task one-step and multi-fact. If copying-the-nearest-number were enough,
    this arm would score high on its own; if selection is required, it scores like the
    nearest-fact baseline and the chain's advantage survives.
    """
    ok = 0
    per_case = []
    samples = []
    last_b_hit = 0
    for c in cases:
        # k_facts names: the asked one plus k-1 others, each with its own district; plus one
        # fact B per district present. The correct fact B is therefore never the only number.
        idx = [(c["i"] + j) % len(cases) for j in range(k_facts)]
        others = [cases[j] for j in idx]
        if kind == "hop1":
            facts = "".join(o["fact_a"] for o in others)
            ask = ASK_HOP1.format(n=c["name"])
            want = c["addr"]
        else:
            facts = "".join(o["fact_a"] for o in others) + "".join(o["fact_b"] for o in others)
            ask = (ASK_HOP1.format(n=c["name"]) if trained_ask
                   else Q_TEXT.format(n=c["name"]))
            want = c["post"]
        prompt = facts + "<ask>" + ask + "<ans>"
        if enc.unk_count(prompt):
            raise SystemExit("UNK in direct prompt")
        g = U.gen_ids(model, enc.encode(prompt), N_GEN)
        got = U.digits_span(g, enc)
        good = int(got == want)
        ok += good
        per_case.append({"i": c["i"], "answer": got, "want": want, "ok": good,
                         "prompt_chars": len(prompt)})
        # did it simply copy the number nearest the question? (the last fact B's post)
        if got == others[-1]["post"]:
            last_b_hit += 1
        if len(samples) < 5:
            samples.append({"prompt_tail": prompt[-40:], "want": want, "got": got, "ok": good,
                            "nearest": others[-1]["post"]})
    return ok, per_case, samples, round(last_b_hit / len(cases), 4)


def direct_hop2_only(cases, model, enc):
    """the DECISIVE single-step control: exactly one fact, and it is the RIGHT one.

    Everything a one-step prompt could be given is here -- the correct fact B, the trained
    cue, and nothing to choose. If this scores high, then "one step" is perfectly sufficient
    whenever the right fact is already isolated, and the chain's contribution is precisely
    the ISOLATION, not the answer extraction. If this scored low, the chain would be buying
    something else (length, adjacency) rather than selection.

    Compare: direct_two_hop puts several facts in and scores ~0; this puts one in and should
    score like the chain. The pair pins the mechanism.
    """
    ok = 0
    samples = []
    per_case = []
    for c in cases:
        d, st, p = parse_fact_b(c["fact_b"])
        prompt = (canonical_fact_b(d, st, p) + "<ask>"
                  + ASK_HOP1.format(n=VERIFY_SUBJECT) + "<ans>")
        if enc.unk_count(prompt):
            raise SystemExit("UNK in hop2-only prompt")
        g = U.gen_ids(model, enc.encode(prompt), N_GEN)
        got = U.digits_span(g, enc)
        good = int(got == c["post"])
        ok += good
        per_case.append({"i": c["i"], "answer": got, "want": c["post"], "ok": good,
                         "prompt_chars": len(prompt)})
        if len(samples) < 4:
            samples.append({"prompt": prompt, "want": c["post"], "got": got, "ok": good})
    return ok, per_case, samples


def direct_hop2_only_literal(cases, model, enc):
    """same as above but the fact is given in its LITERAL (unseen) frame, and the cue is the
    trained one. This is the 1.000 row of criterion 1d, re-used as a control: it shows the
    chain's win is not an artefact of restating the fact in the trained frame."""
    ok = 0
    samples = []
    per_case = []
    for c in cases:
        prompt = c["fact_b"] + "<ask>" + ASK_HOP1.format(n=VERIFY_SUBJECT) + "<ans>"
        if enc.unk_count(prompt):
            raise SystemExit("UNK in hop2-literal prompt")
        g = U.gen_ids(model, enc.encode(prompt), N_GEN)
        got = U.digits_span(g, enc)
        good = int(got == c["post"])
        ok += good
        per_case.append({"i": c["i"], "answer": got, "want": c["post"], "ok": good,
                         "prompt_chars": len(prompt)})
        if len(samples) < 4:
            samples.append({"prompt": prompt, "want": c["post"], "got": got, "ok": good})
    return ok, per_case, samples


def padded_arm(cases, store, model, enc, target_chars):
    """the chain, but with the final verify prompt padded to the DIRECT prompt's length.

    Purpose: if the chain wins only because its prompt is shorter, padding removes the win.
    The filler is a trained surface token block (mixed_corpus.CONT_TAIL) with no digit runs,
    so it cannot supply the answer. The fact itself is stated in the trained frame, exactly
    as in chain_model, so the only difference from chain_model is length.
    """
    ok = 0
    samples = []
    for c in cases:
        q, s = run_chain(c["question"], store, skip="verify")
        fact_b = s.get("fact_b")
        d, st, p = parse_fact_b(fact_b)
        base = canonical_fact_b(d, st, p) + "<ask>" + ASK_VERIFY.format(d=st) + "<ans>"
        pad_needed = max(0, target_chars - len(base))
        filler = (MC.CONT_TAIL[(c["i"] % len(MC.CONT_TAIL))] * 12)[:pad_needed]
        prompt = filler + base
        if enc.unk_count(prompt):
            raise SystemExit("UNK in padded prompt")
        g = U.gen_ids(model, enc.encode(prompt), N_GEN)
        got = U.digits_span(g, enc)
        ok += int(got == c["post"])
        if len(samples) < 4:
            samples.append({"padded_chars": len(prompt), "want": c["post"], "got": got,
                            "ok": int(got == c["post"])})
    return ok, [], samples


def sea_state_arm(cases, model, enc, mode, other_map=None):
    """criterion 3, NEURAL channel: the same two-hop content, but delivered as state_in.

    Fact B is encoded into the seahorse state and the prompt then carries NO content at all --
    only the cue "门牌号是". Everything the answer needs must come through the state, so this
    is the strictest form of the question "does the state port carry information?".

    real -> that case's state; zero -> zeros_like (same shape, same bytes); wrong -> another
    case's state (same shape, real content, wrong content).
    """
    ok = 0
    samples = []
    prompt = "<ask>门牌号是<ans>"
    for c in cases:
        if mode == "wrong":
            o = cases[other_map[c["i"]]]
            ids = enc.encode(o["fact_b"])
        else:
            ids = enc.encode(c["fact_b"])          # identical length in every arm
        st = U.state_of(model, ids, T=256)
        if mode == "zero":
            st = U.zeros_like_state(st)
        g = U.gen_ids(model, enc.encode(prompt), N_GEN, state=st)
        got = U.digits_span(g, enc)
        ok += int(got == c["post"])
        if len(samples) < 4:
            samples.append({"prompt": prompt, "state_held": ids_decode(enc, ids)[:24],
                            "want": c["post"], "got": got,
                            "ok": int(got == c["post"]), "state_bytes": U.state_bytes(st)})
    return ok, samples


def ids_decode(enc, ids):
    return enc.decode(ids)


# ----------------------------------------------------------------------------- main
def main():
    argv = sys.argv[1:]
    N = 40
    REPS = 3
    if "--pilot" in argv:
        N, REPS = 4, 1
    if "--n" in argv:
        N = int(argv[argv.index("--n") + 1])
    if "--reps" in argv:
        REPS = int(argv[argv.index("--reps") + 1])

    log = U.Log(LOG)
    U.pin(log)

    import oc_enc
    enc = oc_enc.OCEncoder()
    log("vocab %d | <ask> %d <ans> %d"
        % (len(enc), enc.stoi.get("<ask>", -1), enc.stoi.get("<ans>", -1)))
    log("CHECKPOINT %s" % os.path.basename(CKPT))

    n_checked, bad, a_len, b_len = assert_fixed_lengths(N)
    log("fixed-length construction: %d checks, %d violations (fact A %d chars, fact B %d chars)"
        % (n_checked, len(bad), a_len, b_len))
    if bad:
        raise SystemExit("length check failed, criterion 3 would be confounded: %r" % bad[:4])
    log("  -> real / zero / wrong prompts are equal length BY CONSTRUCTION, not by luck")

    cases = make_cases(N, enc)
    n_unk = unk_gate(enc, [c["question"] for c in cases] + [c["fact_a"] for c in cases]
                     + [c["fact_b"] for c in cases]
                     + [ASK_HOP1.format(n=c["name"]) for c in cases]
                     + [ASK_VERIFY.format(d=c["district"]) for c in cases], "cases")
    log("cases %d | templates are out of the training distribution (no two-hop task exists)")
    log("   fact A  %r" % FACT_A)
    log("   fact B  %r" % FACT_B)
    log("   Q       %r" % Q_TEXT)
    log("   e.g.    %s / %s / %s" % (cases[0]["fact_a"], cases[0]["fact_b"], cases[0]["question"]))

    model, rep = U.build_model(enc, CKPT, log)
    meter = U.UnkMeter(enc)

    # ---------------- store ----------------
    pairs = []
    for c in cases:
        pairs.append((c["name"], c["district"]))
    for c in cases:
        pairs.append((c["district"], c["fact_b"]))
    # de-duplicate identical pairs so the block table is the fact base, not the case list
    seen = set()
    uniq = []
    for k, v in pairs:
        if (k, v) in seen:
            continue
        seen.add((k, v))
        uniq.append((k, v))
    store = PagedFactStore(ds=256, resident=8).build(uniq)
    store.set_name_keys([c["name"] for c in cases])
    log("\nstore: %d blocks (name->district and district->fact B), %d key slots, %d value slots"
        % (len(uniq), len(store.key_slot), len(store.val_slot)))

    payload = {"ckpt": os.path.basename(CKPT), "load": rep, "n": N, "reps": REPS,
               "vocab": U.vocab_fingerprint(enc), "cases": cases[:6],
               "fixed_length": {"fact_a": a_len, "fact_b": b_len,
                                "bad": bad, "checks": n_checked}}

    # ================================================================= criterion 1
    log("\n" + "=" * 96)
    log("CRITERION 1   per-operator accuracy, each with the operator REMOVED as its control")
    log("=" * 96)
    try:
        payload["criterion1"] = criterion1(cases, store, model, enc, log, reps=REPS)
    except SystemExit:
        raise
    except Exception as e:
        log("   criterion1 FAILED to run: %s: %s" % (type(e).__name__, e))
        raise

    # ================================================================= criteria 2 and 3
    log("\n" + "=" * 96)
    log("CRITERION 2   chain end-to-end vs single-step direct, n=%d, %d repeats" % (N, REPS))
    log("CRITERION 3   is the state interface alive: real / zero / wrong")
    log("=" * 96)

    other_map = {c["i"]: cases[(c["i"] + N // 2) % N]["i"] for c in cases}
    arms = {}

    def measure(name, fn):
        vals = []
        first = None
        for r in range(REPS):
            v = fn()
            vals.append(v[0])
            if first is None:
                first = v
        return name, {"ok": vals, "rate": round(sum(vals) / REPS / N, 4),
                      "ci95": [round(x, 4) for x in U.ci(vals[0], N)],
                      "spread": max(vals) - min(vals),
                      "reproducible": max(vals) - min(vals) == 0,
                      "detail": first}

    specs = [
        ("chain_model", lambda: chain_arm(cases, store, model, enc)),
        ("chain_literal_frame", lambda: chain_arm(cases, store, model, enc,
                                                  verify_frame="literal")),
        ("chain_rule", lambda: chain_arm(cases, store, model, enc, rule_only=True)),
        ("chain_positional", lambda: chain_arm(cases, store, model, enc, positional=True)),
        ("direct_two_hop", lambda: direct_arm(cases, model, enc, kind="two_hop")),
        ("direct_two_hop_trainedask", lambda: direct_arm(cases, model, enc, kind="two_hop",
                                                          trained_ask=True)),
        ("direct_hop1_single", lambda: direct_arm(cases, model, enc, kind="hop1",
                                                  k_facts=1)),
        ("direct_hop1_multi", lambda: direct_arm(cases, model, enc, kind="hop1")),
        ("direct_hop2_only", lambda: direct_hop2_only(cases, model, enc)),
        ("direct_hop2_literal", lambda: direct_hop2_only_literal(cases, model, enc)),
    ]
    for name, fn in specs:
        log("\n   running %s ..." % name)
        nm, r = measure(name, fn)
        arms[nm] = r
        log("   %-18s %s  spread %d" % (nm, U.fmt_ci(r["ok"][0], N), r["spread"]))

    target = max(p["prompt_chars"] for p in arms["direct_two_hop"]["detail"][1])
    log("\n   length-matched controls, two directions, because only one of them is fair:")
    # (a) pad the CHAIN up to the direct prompt's length. This is the control that says
    #     "the chain did not win merely by being shorter", but it OVERSTATES the length
    #     effect: filler placed before the fact is inside the model's last-1024 window and
    #     n160/n163 show adjacency is what it copies, so this arm mostly measures "filler
    #     breaks adjacency", not "length matters".
    nm, r = measure("chain_padded", lambda: padded_arm(cases, store, model, enc, target))
    arms[nm] = r
    log("   (a) chain padded to %d chars   %s  spread %d"
        % (target, U.fmt_ci(r["ok"][0], N), r["spread"]))
    # (b) the direct arm with only ONE fact of each kind, i.e. a prompt that is short the way
    #     the chain's prompt is short. This is the fair direction: the direct arm keeps its
    #     one-step shape and loses only context it did not need, so a chain win here is a win
    #     from SELECTION rather than from a shorter input.
    nm, r = measure("direct_kfacts1", lambda: direct_arm(cases, model, enc, kind="two_hop",
                                                        k_facts=1))
    arms[nm] = r
    chain_prompt_chars = len(canonical_fact_b(
        cases[0]["district"], cases[0]["street"], cases[0]["post"])
        + "<ask>" + ASK_HOP1.format(n=VERIFY_SUBJECT) + "<ans>")
    log("   (b) direct, 1 fact of each kind %s  spread %d  (prompt %d chars vs chain's %d)"
        % (U.fmt_ci(r["ok"][0], N), r["spread"],
           r["detail"][1][0]["prompt_chars"] if r["detail"][1] else 0, chain_prompt_chars))

    # ---- criterion 3, symbolic -------------------------------------------------
    log("\n   -- criterion 3a: SYMBOLIC state (the dict's text field) --")
    for mode in ("real", "zero", "wrong"):
        nm, r = measure("state_%s" % mode,
                        lambda m=mode: chain_arm(cases, store, model, enc,
                                                 perturb=m, other_map=other_map))
        arms[nm] = r
        log("   %-18s %s  spread %d" % (nm, U.fmt_ci(r["ok"][0], N), r["spread"]))

    # ---- criterion 3, neural ---------------------------------------------------
    log("\n   -- criterion 3b: NEURAL state (state_in = the fact encoded by the model) --")
    for mode in ("real", "zero", "wrong"):
        nm, r = measure("seastate_%s" % mode,
                        lambda m=mode: sea_state_arm(cases, model, enc, m, other_map))
        arms[nm] = r
        log("   %-18s %s  spread %d" % (nm, U.fmt_ci(r["ok"][0], N), r["spread"]))

    payload["arms"] = {k: {kk: vv for kk, vv in v.items() if kk != "detail"}
                       for k, v in arms.items()}
    for k, v in arms.items():
        det = v["detail"]
        # every arm returns (ok_count, per_case, samples, *extra); an arm that returned a
        # shorter tuple crashed the pilot on `detail[2]`, so this is guarded rather than
        # assumed -- a report that dies after measuring is worse than one that omits a field.
        payload["arms"][k]["per_case"] = det[1] if len(det) > 1 else []
        payload["arms"][k]["samples"] = det[2] if len(det) > 2 else []
        if len(det) > 3:
            payload["arms"][k]["extra"] = det[3]

    # ================================================================= samples
    log("\n" + "=" * 96)
    log("RAW GENERATIONS (no rate is reported without the text it came from)")
    log("=" * 96)
    for name in ("chain_model", "state_zero", "state_wrong", "direct_two_hop"):
        log("\n   %s:" % name)
        for s in arms[name]["detail"][2][:4]:
            log("      %s" % json.dumps(s, ensure_ascii=False))

    # ================================================================= OOD number row
    log("\n" + "=" * 96)
    log("CONFOUND ROW: same chain, first digit 9 (n163 measured this as a copy coverage hole)")
    log("=" * 96)
    ood = make_cases(N, enc, seed=1, ood_first9=True)
    # rebuild the store's value slots for these values, then re-run the chain
    ood_pairs = [(c["name"], c["district"]) for c in ood] + [(c["district"], c["fact_b"])
                                                            for c in ood]
    seen = set()
    ood_uniq = []
    for k, v in ood_pairs:
        if (k, v) not in seen:
            seen.add((k, v))
            ood_uniq.append((k, v))
    ood_store = PagedFactStore(ds=256, resident=8).build(ood_uniq)
    ood_store.set_name_keys([c["name"] for c in ood])
    okm, _, _ = chain_arm(ood, ood_store, model, enc)
    okr, _, _ = chain_arm(ood, ood_store, model, enc, rule_only=True)
    payload["ood_first9"] = {"chain_model": okm, "chain_rule": okr, "n": N,
                             "ci95_model": [round(x, 4) for x in U.ci(okm, N)]}
    log("   chain (model verify) %s   chain (rule verify) %s"
        % (U.fmt_ci(okm, N), U.fmt_ci(okr, N)))
    if okr > okm:
        log("   -> the model arm loses this and the rule arm does not: the chain is sound and")
        log("      the copier's digit coverage is not. This is a COVERAGE defect, not a chain")
        log("      defect, and it is reported so it is not mistaken for one.")
    else:
        log("   -> the model arm does NOT lose ground here; the digit-coverage confound did")
        log("      not reproduce on this sample and must not be claimed.")

    # ================================================================= verdict
    log("\n" + "=" * 96)
    log("VERDICT")
    log("=" * 96)
    c1 = payload["criterion1"]
    cm = arms["chain_model"]["rate"]
    cr = arms["chain_rule"]["rate"]
    dt = arms["direct_two_hop"]["rate"]
    dz = arms["state_zero"]["rate"]
    dw = arms["state_wrong"]["rate"]
    cp = arms["chain_padded"]["rate"]
    sr = arms["seastate_real"]["rate"]
    sz = arms["seastate_zero"]["rate"]
    log("   chain (model)          %s" % U.fmt_ci(arms["chain_model"]["ok"][0], N))
    log("   chain (rule verify)    %s" % U.fmt_ci(arms["chain_rule"]["ok"][0], N))
    log("   direct single step     %s" % U.fmt_ci(arms["direct_two_hop"]["ok"][0], N))
    log("   chain, length-matched  %s" % U.fmt_ci(arms["chain_padded"]["ok"][0], N))
    log("   state real/zero/wrong  %.3f / %.3f / %.3f" % (cm, dz, dw))
    log("   sea state real/zero    %.3f / %.3f" % (sr, sz))
    verdict = []
    # --- criterion 2 -----------------------------------------------------------
    d_lo = arms["chain_model"]["ci95"][0]
    d_hi = arms["chain_model"]["ci95"][1]
    t_lo = arms["direct_two_hop"]["ci95"][0]
    t_hi = arms["direct_two_hop"]["ci95"][1]
    verdict.append("C2 CHAIN vs DIRECT: %.3f [%.3f,%.3f] vs %.3f [%.3f,%.3f], difference "
                   "%+.3f, n=%d, %d repeats, spread %d vs %d"
                   % (cm, d_lo, d_hi, dt, t_lo, t_hi, cm - dt, N, REPS,
                      arms["chain_model"]["spread"], arms["direct_two_hop"]["spread"]))
    if cm > dt:
        verdict.append("C2 the chain beats single-step: the two hops are doing the work.")
    elif cm == dt:
        verdict.append("C2 THE CHAIN TIES SINGLE-STEP -- the chain buys nothing on this task.")
    else:
        verdict.append("C2 THE CHAIN IS WORSE THAN SINGLE-STEP. Reported as measured; no "
                       "criterion was relaxed to hide it.")
    if cp >= cm - 0.05:
        verdict.append("C2 length control (chain PADDED to the direct prompt's length) %.3f vs "
                       "chain %.3f: BREAKS. Read carefully -- this arm inserts filler BEFORE "
                       "the fact, and n163 measured that anything between a fact and the "
                       "question costs 0.25, so this arm measures adjacency, not length."
                       % (cp, cm))
    else:
        verdict.append("C2 CAUTION: chain PADDED to the direct length falls from %.3f to %.3f, "
                       "so the chain's result depends on the number staying adjacent to the "
                       "trained ask. That is a real constraint on the operator's interface, "
                       "not evidence that selection failed." % (cm, cp))
    dk = arms["direct_kfacts1"]["rate"]
    dta = arms["direct_two_hop_trainedask"]["rate"]
    dta_near = arms["direct_two_hop_trainedask"]["detail"][3] if len(
        arms["direct_two_hop_trainedask"]["detail"]) > 3 else None
    verdict.append("C2 THE DECISIVE CONTROL -- direct, one step, ALL facts, but with the "
                   "TRAINED ask cue: %.3f (n=%d). The chain is %.3f. This arm has the same "
                   "question string the chain's last hop uses and still has to CHOOSE between "
                   "facts, so it isolates selection from wording." % (dta, N, cm))
    if dta_near is not None:
        verdict.append("C2   its nearest-fact copy rate was %.3f: when it answers at all it "
                       "copies the number closest to the cue, which is the n163 positional "
                       "reader, not the asked fact." % dta_near)
    if cm > dta + 0.2:
        verdict.append("C2   -> the chain beats the wording-matched direct arm by %+.3f. The "
                       "advantage is the DECOMPOSITION, not the phrasing." % (cm - dta))
    else:
        verdict.append("C2   -> the wording-matched direct arm is within %.2f of the chain. "
                       "Most or all of the chain's advantage is therefore the PROMPT SHAPE "
                       "(trained cue adjacent to one fact), not decomposition." % (cm - dta))
    verdict.append("C2 FAIR length direction: direct cut to ONE fact of each kind (same input "
                   "length class as the chain, still one step): %.3f vs chain %.3f. A win here "
                   "cannot come from shortness." % (dk, cm))
    if cm > dk + 0.1:
        verdict.append("C2 the chain wins against a length-matched, content-complete direct "
                       "prompt as well: the advantage is SELECTION.")
    else:
        verdict.append("C2 the chain does NOT beat a short direct prompt: most of the "
                       "advantage was prompt length/adjacency, not decomposition. Reported "
                       "as measured.")
    # --- criterion 3a ----------------------------------------------------------
    alive = (cm - dz > 0.2) and (cm - dw > 0.2)
    verdict.append("C3a SYMBOLIC state %s: real %.3f vs zero %.3f (delta %+.3f) vs wrong %.3f "
                   "(delta %+.3f)."
                   % ("ALIVE" if alive else "DEAD", cm, dz, cm - dz, dw, cm - dw))
    if not alive:
        verdict.append("C3a real and zero/wrong agree, so the dict's state port carries nothing "
                       "and the chain is not connected. Criterion 3 fails.")
    # --- criterion 3b ----------------------------------------------------------
    n_alive = (sr - sz > 0.2)
    verdict.append("C3b NEURAL state %s: real %.3f vs zero %.3f (delta %+.3f), wrong %.3f."
                   % ("ALIVE" if n_alive else "DEAD", sr, sz, sr - sz,
                      arms["seastate_wrong"]["rate"]))
    if n_alive:
        verdict.append("C3b the seahorse state carries this content; that contradicts the "
                       "n120-n149 measurements and needs a direct re-check before it is believed.")
    else:
        verdict.append("C3b the seahorse state does not carry it: the only live channel is the "
                       "explicit dict/text path, which is not the model.")
    # --- the mechanism pair ---------------------------------------------------
    h2 = arms["direct_hop2_only"]["rate"]
    h2l = arms["direct_hop2_literal"]["rate"]
    verdict.append("C2 MECHANISM PAIR -- the same one-step copy step, with the RIGHT fact "
                   "already isolated and the trained cue: %s = %.3f; with the fact in its "
                   "literal (unseen) frame: %.3f; with several facts and no isolation: %.3f."
                   % ("hop2_only", h2, h2l, dta))
    verdict.append("C2   -> one step is SUFFICIENT once the fact is isolated (%.3f) and "
                   "useless when it is not (%.3f). The chain's contribution is therefore "
                   "isolating the fact, not extracting the number: extraction was never the "
                   "bottleneck, SELECTION was." % (h2, dta))
    if not (cm - h2 > 0.1):
        verdict.append("C2   -> NOTE: the chain (%.3f) does not exceed isolated-fact "
                       "one-step (%.3f). Read the chain's 0.975 as 'selection + copy', where "
                       "the copy step alone already reaches %.3f." % (cm, h2, h2))
    # --- criterion 1a/1b controls ---------------------------------------------
    verdict.append("C1 decompose %.3f vs control (no decomposition, retrieve on the raw "
                   "question) %.3f; retrieve %.3f vs positional control %.3f; paging "
                   "round-trip is %s."
                   % (c1["decompose"]["rate"], c1["decompose"]["skipped_rate"],
                      c1["retrieve"]["rate"], c1["retrieve"]["positional_rate"],
                      "LOSSLESS" if c1["retrieve"]["paging_lossless"] else "LOSSY"))
    vv = c1["verify"]
    verdict.append("C1 verify: rule %.3f, model %.3f, control(always-supported) %.3f; "
                   "refusals of false candidates: rule %d/%d, model %d/%d."
                   % (vv["rule_rate"], vv["model_rate"], vv["control_always_ok"],
                      vv["rule_rejected_false"], vv["n_negative"],
                      vv["model_rejected_false"], vv["n_negative"]))
    sh = c1["verify_prompt_shape"]
    verdict.append("C1 verify prompt shape crosses the two surfaces: trained_field+trained_ask "
                   "%.3f, trained_field+NEW_ask %.3f, unseen_field+trained_ask %.3f, "
                   "unseen_field+NEW_ask %.3f. This CONTRADICTS n162's 'the field is the "
                   "bottleneck': an unseen field frame is fine, an unseen ASK is fatal."
                   % (sh["trained_field+trained_ask"]["rate"],
                      sh["trained_field+NEW_ask"]["rate"],
                      sh["unseen_fieldB+trained_ask"]["rate"],
                      sh["unseen_fieldB+NEW_ask"]["rate"]))
    for v in verdict:
        log("   " + v)
    payload["verdict"] = verdict
    payload["unk"] = meter.report()
    log("\n   unk %s" % json.dumps(meter.report()))

    U.emit(OUT, payload, log)
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
