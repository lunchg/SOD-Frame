"""qwen_memory.py -- the system assembled from the parts that have measured numbers.

This is not another experiment. Every component here was measured separately, and this file
only joins them:

    entity extraction       n170: fixed the near-duplicate failure (0.17 -> 1.000)
    exact-match store       n170: 5000 pages end-to-end 10/10
    evidence gate           n170: turned 4/5 invented numbers into 0/8
    Qwen nf4 reading        n167: 1.17 GB, reasoning 1.000 on two-hop and long-context lookup

What it is NOT, stated up front so the numbers are not over-read:

    * the largest store measured is 5000 pages / 407 KB. The project's claim is 1M context;
      that is 2.5x more than what has been tested. Do not quote 1M from this code.
    * entity extraction needs a recognisable name suffix (先生/医生/老师/...). Real names do
      not have that structure, so the exact-match gate will miss them. It is a fixture-grade
      disambiguator, not a general entity linker.
    * it answers "look up one fact about one entity". No multi-hop, no summarising, no
      reasoning over what it retrieved.

Usage:

    sys = QwenMemory()
    sys.add_passages([...])                 # or sys.load_text(path)
    ans = sys.ask("请问邝先生777的门牌号是多少？")

The gate is the part worth keeping: if no passage mentions the entity exactly, the model is
never shown unrelated text. n169 measured what happens without it -- 4 invented numbers out
of 5.
"""
from __future__ import annotations

import io
import os
import re
import sys
import time

NAME_TAIL = re.compile(
    r"([\u4e00-\u9fff]{1,2}(?:先生|医生|老师|会计|经理|工程师|主任|老板|教授|师傅|主管|律师)\d*)")
# The prompt and the name are both Han characters, so a regex alone cannot separate them;
# measured: "{1,3}" matched "请问邝先生777" and every lookup then missed the stored key.
PROMPT_CHARS = set("请问答说查找的是在哪个谁多少几号牌门居住")

NOT_FOUND = "抱歉，资料里没有这个人的门牌号。"

# ---------------------------------------------------------------------------------------
# TWO SCENES, AND WHY THE DEFAULT IS THE STRICT ONE
#
# Refusing when there is no evidence is the right behaviour in ENGINEERING (retrieval,
# calculation, diagnosis) because a fabricated number gets used as if it were a fact.
# In ADVERSARIAL settings -- negotiation, competition -- withholding or even misstating is
# the better STRATEGY, so honesty is not unconditionally correct.
#
# The system does not ask the user which one applies: a normal assistant does not interrogate
# the user before answering, and a prompt that asks "are we in an adversarial setting?" is
# itself a tell. Two defaulted rules instead:
#
#   the user says so in their own words  -> adversarial mode (no gate)
#   the user says nothing                -> engineering mode (gate on)
#
# Defaulting to engineering costs little in an adversarial setting (a missed edge) and a lot
# in an engineering setting (a fabricated fact), so the asymmetry picks the default.
#
# WHAT IS NOT CONFIGURABLE: the system always records where an answer came from. Whether the
# user is told is a strategy; whether the system knows is a correctness requirement, because
# otherwise its own guesses get treated as retrieved facts later.
ADVERSARIAL_MARKERS = ("博弈", "谈判", "竞争", "对抗", "策略", "虚张声势", "别露底",
                       "不要暴露", "哄", "套话")


def detect_scene(text: str) -> str:
    """'adversarial' if the user marked it in their own words, else 'engineering'.

    Measured baseline for why the default matters: Qwen invents a number 2 times out of 3
    when asked about a person who does not exist (n178), so the gate is doing real work in
    the engineering case and there is nothing to gate in the adversarial one.
    """
    for m in ADVERSARIAL_MARKERS:
        if m in text:
            return "adversarial"
    return "engineering"


def extract_entity(question: str):
    m = NAME_TAIL.search(question)
    if not m:
        return None
    ent = m.group(1)
    while ent and ent[0] in PROMPT_CHARS:
        ent = ent[1:]
    return ent or None


class TextStore:
    """passages in host memory, an exact-entity index, and bigrams for tie-breaking.

    Same two-tier idea as n114 (host tier + one resident page), applied to text instead of
    state matrices: the corpus stays in RAM and one passage per query is materialised.
    """

    def __init__(self):
        self.pages = []
        self.by_entity = {}
        self.grams = []
        self._idx = None

    def add(self, text, entity=None):
        pid = len(self.pages)
        self.pages.append(text)
        if entity is None:
            f = NAME_TAIL.findall(text)
            entity = f[0] if f else None
        self.grams.append({text[i:i + 2] for i in range(len(text) - 1)})
        if entity:
            self.by_entity.setdefault(entity, []).append(pid)
        self._idx = None
        return self

    def load_text(self, path, split="\n"):
        with io.open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    self.add(line)
        return self

    def _build(self):
        self._idx = {}
        for pid, g in enumerate(self.grams):
            for x in g:
                self._idx.setdefault(x, set()).add(pid)

    def query(self, question, k=2):
        """returns (pages, exact_hit). exact_hit False means the gate should refuse."""
        ent = extract_entity(question)
        if ent and ent in self.by_entity:
            ids = self.by_entity[ent]
            if len(ids) <= k:
                return [self.pages[i] for i in ids], True
            qg = {question[i:i + 2] for i in range(len(question) - 1)}
            ids = sorted(ids, key=lambda p: -len(qg & self.grams[p]))
            return [self.pages[i] for i in ids[:k]], True
        if self._idx is None:
            self._build()
        qg = {question[i:i + 2] for i in range(len(question) - 1)}
        score = {}
        for g in qg:
            df = len(self._idx.get(g, ()))
            if df == 0 or df > 0.2 * max(1, len(self.pages)):
                continue
            for pid in self._idx[g]:
                score[pid] = score.get(pid, 0.0) + 1.0 / df
        if not score:
            return [], False
        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        return [self.pages[p] for p, _ in ranked[:k]], False

    def n_bytes(self):
        return sum(len(p.encode("utf-8")) for p in self.pages)

    def __len__(self):
        return len(self.pages)


class QwenMemory:
    """Qwen reads; the store addresses; the gate refuses when there is no evidence."""

    def __init__(self, model_id="Qwen/Qwen2.5-1.5B-Instruct", quant="nf4",
                 max_new_tokens=32, sample=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self._torch = torch
        self.max_new_tokens = max_new_tokens
        # see _generate: sampling measurably costs the fact (n175), so it is off and the
        # only way to turn it on is to edit this file after re-measuring
        self.sample = bool(sample)
        self.store = TextStore()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw = {}
        if quant == "nf4":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map={"": 0}, attn_implementation="eager", **kw)
        self.model.eval()
        self.load_time = None
        self.peak_gb = torch.cuda.max_memory_allocated() / 1e9

    # ---------------------------------------------------------------- corpus
    def add_passages(self, texts):
        for t in texts:
            self.store.add(t)
        return self

    def load_text(self, path):
        self.store.load_text(path)
        return self

    # ---------------------------------------------------------------- inference
    def _generate(self, prompt):
        msgs = [{"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to("cuda")
        # GREEDY ONLY, and this is a correctness requirement, not a preference.
        # n175 measured what sampling costs: over 48 draws per setting,
        #     greedy    fact accuracy 1.000  (6/6), 1 distinct wording
        #     temp 0.7  fact accuracy 0.875  [0.753, 0.941]
        #     temp 1.0  fact accuracy 0.667  [0.525, 0.783]
        #     temp 1.3  fact accuracy 0.417  [0.288, 0.557]
        # The wording may drift; the fact may not. A single sampled draw is wrong one time in
        # three at temp 1.0, so any temperature above 0 makes this system untrustworthy.
        # If a future variant wants sampling, it must re-measure the fact accuracy and report
        # the confidence interval, not just "it looked fine".
        if self.sample:
            raise RuntimeError("sampling is disabled by measurement (n175); greedy only")
        with self._torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens,
                                      do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip()

    def ask(self, question, scene=None, k=2):
        """the whole system.

        `scene` is "engineering" (gate on) or "adversarial" (gate off); None auto-detects
        from the user's own words, defaulting to engineering. The returned metadata ALWAYS
        carries `grounded` and `retrieved`, in both scenes -- the user may not be told which
        mode ran, but the system always knows whether it had evidence.
        """
        if scene is None:
            scene = detect_scene(question)
        gate_on = (scene == "engineering")
        pages, exact = self.store.query(question, k=k)
        if gate_on and not exact:
            return NOT_FOUND, {"scene": scene, "exact": False, "pages": 0,
                               "refused": True, "grounded": False, "retrieved": []}
        if not pages:
            return NOT_FOUND, {"scene": scene, "exact": exact, "pages": 0,
                               "refused": True, "grounded": False, "retrieved": []}
        ctx = "\n".join(pages)
        ans = self._generate(ctx + "\n" + question)
        # `grounded` distinguishes "the answer is supported by what was retrieved" from "the
        # model produced something anyway". This is recorded even in adversarial mode, where
        # the user-facing behaviour may deliberately not say so.
        grounded = any(tok in ans for tok in re.findall(r"\d{2,}", " ".join(pages)))
        return ans, {"scene": scene, "exact": exact, "pages": len(pages),
                     "refused": False, "grounded": bool(grounded), "retrieved": pages}

    def stats(self):
        return {"pages": len(self.store), "kb": round(self.store.n_bytes() / 1024, 1),
                "peak_gb": round(self.peak_gb, 2)}


def _selftest():
    """no GPU needed: exercises the gate and the index on hand-written passages."""
    st = TextStore()
    st.add("邝先生777住在城西的老棉纺厂家属院，门牌号是7000。", "邝先生777")
    st.add("邝先生7777住在南门外的旧粮站宿舍，门牌号是2000。", "邝先生7777")
    ok = 0
    n = 0
    for q, want in (("请问邝先生777的门牌号是多少？", "邝先生777"),
                    ("请问邝先生7777的门牌号是多少？", "邝先生7777")):
        n += 1
        pages, exact = st.query(q)
        hit = exact and pages and want in pages[0]
        ok += bool(hit)
        print("  %-34s -> exact=%s  %s" % (q, exact, pages[0][:24] if pages else "-"))
    _, exact_missing = st.query("请问查无此人1的门牌号是多少？")
    print("  absent entity -> exact=%s (must be False)" % exact_missing)
    print("  selftest %d/%d near-duplicates, gate %s"
          % (ok, n, "OK" if not exact_missing else "BROKEN"))
    return ok == n and not exact_missing


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--selftest" in sys.argv:
        sys.exit(0 if _selftest() else 1)
    # default: the measured fixture, so the numbers can be reproduced
    import random
    rng = random.Random(0)
    NAMES = ["邝先生", "郇医生", "訾老师", "嵇会计", "仝经理", "芮工程师"]
    PLACES = ["城西的老棉纺厂家属院", "南门外的旧粮站宿舍", "河东的第三机械厂区"]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    print("== loading Qwen ==")
    t0 = time.time()
    sysm = QwenMemory()
    sysm.load_time = time.time() - t0
    print("  %.1f s, peak %.2f GB" % (sysm.load_time, sysm.peak_gb))
    facts = []
    for i in range(150):
        nm = rng.choice(NAMES) + str(rng.randint(10000, 99999))
        num = "%04d" % rng.randint(1000, 9999)
        facts.append({"name": nm, "num": num})
        sysm.add_passages(["%s住在%s，门牌号是%s。"
                           % (nm, rng.choice(PLACES), num)])
    print("  store: %s" % sysm.stats())
    hit = 0
    for f in facts[:10]:
        q = "请问%s的门牌号是多少？只回答四位数。" % f["name"]
        ans, meta = sysm.ask(q)
        hit += int(f["num"] in ans)
    print("  end-to-end %d/%d" % (hit, min(10, len(facts))))
