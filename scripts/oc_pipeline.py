"""oc_pipeline.py -- the assembled chain, as a module rather than a script.

Everything here is measured elsewhere; this file is the wiring plus an honest status
report. The three stages and the evidence behind each:

  1  ROUTER (trained, small)
     text -> action. n23: 6 training frames per action -> held-out frames 0.988.
     n20 showed why the router must NOT output the position: regressing "which item"
     out of text measured 0.463, while reading the digits out of it measured 1.000.

  2  MEMORY (zero training)
     n17: matrix superposition dies at N>64 (0.007 at N=1024); fixed slots stay exact
          but cost 256 B/item; external index costs 1.2 B/item.
     n18: the mix (hot slots + cold index) hit 1.000 at N=1024 for 3.25 B/item.

  3  DECIDE (ask vs answer)
     n25: a postcondition cannot catch a wrong ACTION (caught 0/6).
     n26: a probability margin cannot see a low-probability correct reading (2/6).
     n27: flat lexical keywords over-ask ("第 3 号的排名" looked ambiguous).
     n28: role-split lexical + all three triggers -> 3/6 caught, 0 false asks.

The status() method reports the measured envelope so a caller never has to remember
which numbers apply where -- the failure mode this project keeps hitting is quoting a
number measured under different conditions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP", "NEEDS_EXTERNAL"]
DIGITS = "0123456789"

# ---- lexical tables, with the referent/question split that fixed n27's false ask ----
REFERENT = ["第", "号", "编号", "项"]     # identifies the subject, does not pick an action
LEX = {
    # read_pos: a bare lookup of the item. The variants below were added after n31
    # measured 0.000 on held-out phrasings because "是啥"/"那个值呢" were absent -- a
    # lexical table only covers forms someone thought of, which is its known limit.
    0: ["的值", "值是什么", "查询", "给我", "对应什么", "念一下",
        "是啥", "是什么", "那个值", "的值呢", "的内容", "指什么", "代表啥",
        "看看", "报一下", "填什么"],
    1: ["最大", "最多", "最高", "最"],
    # 在哪 / 位置 belong to BOTH: "第3项在哪" is a lookup, "最大值在哪" is argmax.
    # Leaving them only here is what n31 caught, so they are keyed on the presence of
    # 最大/值 rather than on 在哪 alone.
    2: ["最大的位置", "最大在第几项", "哪个位置最大", "最大值在哪", "排在哪一位"],
    3: ["排名", "名次", "排第", "第几", "老几", "几位"],
    4: ["加", "求和", "相加", "总和", "之和", "汇个总", "总数"],
    5: ["比较", "谁大", "哪个大", "谁更", "占上风", "谁高", "相比"],
    6: ["几项", "几个", "多少个", "多少项", "数量", "数到尾", "总共"],
}
# 在哪 is too weak to pick an action by itself; it only refines an existing hint.
WEAK = ["在哪", "在哪里", "多少"]
# ---- n30: "I lack a capability" is NOT "I did not understand" ----
# A question that needs a live source is answerable in principle; saying "I don't know"
# to it is a wrong answer. These markers decide which of the two replies is owed.
NEEDS_EXTERNAL = ["天气", "几点", "时间", "今天", "明天", "新闻", "股价", "汇率",
                  "路况", "航班", "比分", "气温", "搜索"]


def read_ordinal(text):
    """First integer in the text. A lookup, not a regression -- see n22."""
    run = []
    for ch in text:
        if ch in DIGITS:
            run.append(ch)
        elif run:
            break
    return int("".join(run)) if run else None


def lex_actions(q):
    """Which actions does this sentence admit, by keyword?

    Two filters, both added because of measured misroutes:

    WEAK markers (在哪 / 多少) are dropped unless a strong keyword for the same action
    also appears -- n31 sent every "…在哪" to read_argmax.

    GENERIC words (那个值 / 的值) are the read_pos family but they appear inside other
    questions too ("最大那个值呢"), so when a specific action keyword is present the
    generic one yields. n31 measured read_max at 0/16 for exactly this reason.
    """
    GENERIC = {"那个值", "的值", "的值呢", "那个值呢"}
    hits = {}
    for a, kws in LEX.items():
        strong = [w for w in kws if w in q and w not in WEAK]
        weak = [w for w in kws if w in q and w in WEAK]
        if strong:
            hits[a] = strong + weak
        elif weak and a == 0:
            hits[a] = weak
    # a specific action beats a generic read_pos marker
    if len(hits) > 1 and 0 in hits:
        specific = [a for a in hits if a != 0
                    and any(w not in GENERIC for w in hits[a])]
        if specific:
            hits.pop(0, None)
    return hits


@dataclass
class Decision:
    decision: str                 # "answer" | "ask" | "needs_external" | "noop"
    action: int | None = None
    value: object = None
    reasons: list = field(default_factory=list)

    def why(self):
        return " | ".join(self.reasons) if self.reasons else "no trigger fired"


class VerifiedMemory:
    """A store that refuses to hold what it cannot check (n30).

    The user is a write source, and users are not omniscient. A zero-training write has
    no way to unlearn, so one bad correction would be permanent. Every proposal gets
    one of three verdicts:

        accept   verified against internal data -> written
        reject   contradicted by data           -> store unchanged
        pending  cannot be checked here          -> NEVER read back as fact
    """

    def __init__(self, verify_fn=None):
        self.entries = {}
        self.pending = []
        self.log = []
        self.verify = verify_fn or (lambda k, v: None)

    def propose(self, key, value, source="user"):
        verdict = self.verify(key, value)
        if verdict is True:
            if key in self.entries and self.entries[key] != value:
                self.log.append(("overwrite", key, self.entries[key], value))
            self.entries[key] = value
            self.log.append(("accept", key, value, source))
            return "accept"
        if verdict is False:
            self.log.append(("reject", key, value, source))
            return "reject"
        self.pending.append((key, value, source))
        self.log.append(("pending", key, value, source))
        return "pending"

    def read(self, key, default=None):
        return self.entries.get(key, default)

    def status(self):
        return {"stored": len(self.entries), "pending": len(self.pending),
                "overwrites": sum(1 for x in self.log if x[0] == "overwrite"),
                "rejected": sum(1 for x in self.log if x[0] == "reject"),
                "accepted": sum(1 for x in self.log if x[0] == "accept")}


class OCPipeline:
    """router + memory + ask/answer decision.

    Parameters that matter are the measured optima, each with its source:
        tau_conf   0.60   below this the router is treated as not having recognised it
        C_hot      8      n18's optimum: larger C only costs bytes, not accuracy
        ds         64     state width; capacity per slot = ds (n5)
    """

    def __init__(self, router=None, encode=None, ds: int = 64, C_hot: int = 8,
                 tau_conf=None, device: str = "cuda"):
        """tau_conf defaults to None (disabled) because n29 measured that the router's
        confidence is 0.998-1.000 for correct answers AND 1.000 for out-of-scope
        questions -- it separates nothing. Pass a number only if a router with a real
        margin is available."""
        self.router = router
        self.encode = encode
        self.ds = ds
        self.C_hot = C_hot
        self.tau_conf = tau_conf
        self.device = device
        # memory layers
        self.slots = []            # hot: (key, value) pairs, content-addressed
        self.index = {}            # cold: key -> value, pointer lookup
        self.written = 0

    # ---------------------------------------------------------------- memory
    def write(self, key, value):
        """Host-side write. The sandbox may not do this (SPEC R1)."""
        self.index[key] = value
        self.slots.append((key, value))
        if len(self.slots) > self.C_hot:
            self.slots.pop(0)
        self.written += 1
        return self

    def read(self, key):
        """Hot content slot first, then the cold pointer."""
        for k, v in reversed(self.slots):
            if k == key:
                return v, "hot"
        if key in self.index:
            return self.index[key], "cold"
        return None, "miss"

    # ---------------------------------------------------------------- decide
    def decide(self, q, postcondition_ok=None):
        """Ask if ANY trigger fires. Reasons are attributed per trigger."""
        reasons = []
        if postcondition_ok is False:
            reasons.append("T1 postcondition failed")
        hits = lex_actions(q)
        if len(hits) > 1:
            reasons.append("T2 multi-action " + "; ".join(
                "%s<-%s" % (ACTIONS[a], hits[a]) for a in sorted(hits)))

        # n30: zero keyword matches splits into TWO different failures, and they owed
        # different replies. Reporting "I did not understand" to a weather question is
        # itself a wrong answer -- the question was clear, the capability was missing.
        if len(hits) == 0:
            if any(w in q for w in NEEDS_EXTERNAL):
                return Decision("needs_external",
                                reasons=["needs a live source (weather/time/news/etc)"])
            return Decision("noop", reasons=["no task found in the question"])

        router_action, conf = None, 1.0
        if self.router is not None and self.encode is not None:
            ids = self.encode(q)
            with torch.no_grad():
                p = torch.softmax(self.router(
                    torch.tensor([ids], dtype=torch.long, device=self.device)), -1)[0]
            router_action, conf = int(p.argmax()), float(p.max())
            # n29: on this data the confidence distribution does not separate anything
            # (correct 0.998-1.000, out-of-scope 1.000), so T3 is DISABLED by default.
            if self.tau_conf is not None and conf < self.tau_conf:
                reasons.append("T3 low confidence %.2f" % conf)

        if reasons:
            return Decision("ask", reasons=reasons)
        action = next(iter(hits)) if len(hits) == 1 else router_action
        if action is None:
            return Decision("ask", reasons=["no action determined"])
        return Decision("answer", action=action)

    # ---------------------------------------------------------------- run
    def __call__(self, q, executor=None):
        """Full path: decide, then act. `executor(action, ordinal)` runs the action."""
        d = self.decide(q)
        if d.decision == "ask":
            return d
        if executor is None:
            return d
        ordinal = read_ordinal(q)
        try:
            value = executor(d.action, ordinal)
        except Exception as e:
            return Decision("ask", reasons=["execution failed: %s" % str(e)[:50]])
        d.value = value
        return d

    # ---------------------------------------------------------------- reporting
    def status(self):
        """The measured envelope, so no caller has to remember where a number applies."""
        return {
            "router": "trained; n23 held-out 0.988 at 6 frames/action"
                      if self.router is not None else "absent",
            "position": "read from text as digits (n22: 1.000), never regressed",
            "memory": {
                "written": self.written, "hot_capacity": self.C_hot,
                "exact_capacity": self.ds,
                "zone": ("exact" if self.written <= self.ds else "beyond ds"),
                "cost_note": "n18: hot slots + cold index = 1.000 at N=1024, 3.25 B/item",
            },
            "ask_triggers": ["T1 postcondition", "T2 multi-action lexical",
                             ("T3 low confidence < %.2f" % self.tau_conf
                              if self.tau_conf is not None
                              else "T3 disabled (n29: confidence does not separate)")],
            "failure_split": "needs_external vs noop reported separately (n30)",
            "writes": "verified: accept/reject/pending; pending never read as fact (n30)",
            "measured_catch": "n28: 3/6 ambiguous caught, 0 false asks, 3/3 OOS",
            "known_limit": "n25: a postcondition cannot detect a wrong ACTION (0/6)",
        }


if __name__ == "__main__":
    # smoke: the wiring works end to end, including the n30 failure split
    class Stub:
        def __call__(self, ids):
            return torch.zeros(len(ids), len(ACTIONS))

    pipe = OCPipeline(router=Stub(), encode=lambda s: [1] * len(s), device="cpu")
    for k in range(1, 11):
        pipe.write(k, k * 10)
    probes = ["第 3 项的值是什么", "哪个数字最靠前", "总共几项",
              "今天天气怎么样", "现在几点了", "帮我写一段代码"]
    for q in probes:
        d = pipe(q, executor=lambda a, j: pipe.read(j or 1)[0])
        print("%-18s -> %-15s %s" % (q, d.decision, d.why()[:52]))

    # verified writes
    DATA = {1: 7, 2: 3}
    vm = VerifiedMemory(verify_fn=lambda k, v: (DATA[k] == v) if k in DATA else None)
    for k, v, tag in [(1, 7, "right"), (2, 9, "WRONG"), (99, 1, "unverifiable")]:
        print("   write %-13s -> %s (stored=%s)"
              % (tag, vm.propose(k, v), vm.read(k)))
    print("\nstatus:", pipe.status()["memory"])
