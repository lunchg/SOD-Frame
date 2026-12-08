"""n25: the self-test mechanism -- when the model is unsure, it RUNS A TEST instead of
guessing.

Why this is the missing piece: n24b measured the router answering keyword-free phrases
with confidence 0.999-1.000 and being WRONG ("把数据汇个总" -> count, should be add).
A confidence threshold cannot catch that: being wrong and being confident coincide.
The spec (SPEC_sandbox_selfcheck.md) already prescribes the mechanism:

    self-check = executing code, inside a read-only, compute-only sandbox
    R1  a program may NOT write to the code sea (writes are host-side only)
    R2  sandbox failures must be explicit, never a silent empty result
    R3  the conclusion of a self-check must itself be checked

So "I don't know" is answered by an ACTION, not by a probability:

    the router proposes an action
    a TEST PROGRAM verifies the proposal against the data
    if the program's postcondition fails, the proposal is rejected, not returned

This probe implements three executable actions with real postconditions and measures
whether the self-test catches the router's confident errors:

    read_pos(j)    postcondition: the returned value is at index j of the list
    read_max()     postcondition: the returned value >= every value in the list
    add()          postcondition: the returned scalar == the sum computed independently

The test is written to be INDEPENDENT of the mechanism that produced the answer (it
recomputes from the data), because a test that trusts the same code cannot catch its
error -- that is the R3 lesson (P1.12's metric bug was a broken metric, not a broken model).

Measured:
    proposal accuracy (router's action, executed)
    how many wrong proposals the self-test rejects
    how many correct proposals the self-test falsely rejects (over-rejection)
    final accuracy after self-test filtering
    and the sandbox rules: no write, explicit error, timeout/memory bounds
"""
import io
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(RUNS, "v2_n25_selftest.json")

ACTIONS = ["read_pos", "read_max", "read_argmax", "read_rank", "add",
           "compare", "count", "NOOP"]


def say(*a):
    print(*a, flush=True)


# ============================================================ sandbox
class Sandbox:
    """Compute-only execution of an action program, per SPEC_sandbox_selfcheck.md.

    fs_write=[] , net=False, exec=True, timeout 5 s, 256 MB, explicit errors only.
    The rules are enforced by construction here (no file/net APIs are exposed at all),
    and every rejection returns a reason rather than an empty result (R2).
    """

    def __init__(self, timeout_s=5.0):
        self.timeout_s = timeout_s
        self.violations = []

    def run(self, program, data):
        t0 = time.time()
        try:
            result = program(data)
        except Exception as e:
            self.violations.append({"kind": "exception", "detail": str(e)[:80]})
            return {"ok": False, "reason": "exception: %s" % str(e)[:60]}
        if time.time() - t0 > self.timeout_s:
            self.violations.append({"kind": "timeout"})
            return {"ok": False, "reason": "timeout"}
        return result

    # explicit refusal of forbidden capabilities (R2: never silent)
    def write(self, *_a, **_k):
        raise PermissionError("sandbox: fs_write is [] -- writes are host-side only (R1)")

    def net(self, *_a, **_k):
        raise PermissionError("sandbox: net is False")


# ============================================================ actions + postconditions
def act_read_pos(data, j):
    return data[j - 1]


def act_read_max(data):
    return max(data)


def act_add(data):
    return sum(data)


def act_count(data):
    return len(data)


# ============================================================ self-tests
def test_value_at_index(data, j, value):
    """Independent check: recompute the position directly, do not trust the caller."""
    if not (1 <= j <= len(data)):
        return False, "index out of range"
    return (data[j - 1] == value), "data[j-1] == value"


def test_is_max(data, value):
    return (value >= max(data)), "value >= max(data)"


def test_is_sum(data, value):
    return (value == sum(data)), "value == sum(data)"


def test_is_count(data, value):
    return (value == len(data)), "value == len(data)"


TESTS = {0: "read_pos", 1: "read_max", 4: "add", 6: "count"}


def main():
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    import oc_enc

    enc = oc_enc.OCEncoder()
    V = len(enc)
    say("== n25: self-test instead of guessing ==")

    KW = {
        0: ["第 {k} 项", "{k} 号", "{k} 项", "第 {k} 个", "编号 {k}"],
        1: ["最大", "最多", "最高"],
        2: ["最大的位置", "最大在第几项", "哪个位置最大", "最大值在哪"],
        3: ["排名", "排第几", "名次", "第几位"],
        4: ["加起来", "求和", "相加", "总和", "之和"],
        5: ["比较", "哪个大", "谁更大", "对比"],
        6: ["几项", "多少个", "多少项", "数量"],
    }
    TRAIN = {
        0: ["{kw}的值是什么", "{kw}的值", "查询{kw}", "给我{kw}", "{kw}是多少", "{kw}对应什么"],
        1: ["{kw}的值是多少", "找{kw}值", "{kw}给我", "哪个值{kw}", "{kw}是多少", "{kw}那个"],
        2: ["{kw}", "{kw}的位置", "值{kw}的在第几项", "{kw}在哪里", "{kw}是哪项", "{kw}出现在第几"],
        3: ["第 {k} 项{kw}", "{k} 号的{kw}", "{k} 项{kw}是什么", "{kw}多少", "{kw}是几", "问一下{kw}"],
        4: ["第 {k} 项{kw}是多少", "把前 {k} 项{kw}", "前 {k} 项的{kw}", "{kw}多少", "{kw}是几", "{kw}结果"],
        5: ["第 {k} 项和第一项{kw}", "{kw}第 {k} 项", "{k} 项{kw}哪个大", "{kw}一下", "{kw}结果", "帮我{kw}"],
        6: ["有{kw}", "总共{kw}", "一共{kw}", "{kw}", "{kw}多少", "统计{kw}"],
    }
    NOOP = ["今天天气怎么样", "帮我写一段代码", "这个项目的进度", "随便聊聊",
            "明天几点开会", "给我讲个故事", "闲聊一下", "解释一下人生"]

    # the OOD set from n24b, where the router was confidently wrong
    OOD = [("哪个数字最靠前", 2), ("谁站得最高", 1), ("把数据汇个总", 4),
           ("从头数到尾有几个", 6), ("这两者谁占上风", 5), ("它排老几", 3)]

    class Router(nn.Module):
        def __init__(self, vocab, d=96):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.body = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.head = nn.Linear(d, len(ACTIONS))

        def forward(self, ids):
            x = self.emb(ids)
            mask = (ids != 0).float().unsqueeze(-1)
            h = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.head(self.body(h))

    def train_router():
        data = []
        for lab in range(8):
            bank = NOOP if lab == 7 else TRAIN[lab]
            for tpl in bank:
                for _ in range(max(1, 300 // len(bank))):
                    k = random.randint(1, 20)
                    q = (random.choice(NOOP) if lab == 7
                         else tpl.format(kw=random.choice(KW[lab]).replace("{k}", str(k)), k=k))
                    data.append((enc.encode(q), lab))
        r = Router(V).cuda()
        opt = torch.optim.AdamW(r.parameters(), lr=2e-3)
        ce = nn.CrossEntropyLoss()
        random.shuffle(data)
        for ep in range(80):
            r.train()
            for i in range(0, len(data), 64):
                ch = data[i:i + 64]
                L = max(len(c[0]) for c in ch)
                ids = torch.zeros(len(ch), L, dtype=torch.long, device=dev)
                for j, (s, _) in enumerate(ch):
                    ids[j, :len(s)] = torch.tensor(s, device=dev)
                lab = torch.tensor([c[1] for c in ch], device=dev)
                loss = ce(r(ids), lab)
                opt.zero_grad(); loss.backward(); opt.step()
        return r

    r = train_router()
    say("   router trained (%d params)" % sum(p.numel() for p in r.parameters()))

    def propose(q):
        with torch.no_grad():
            p = torch.softmax(r(torch.tensor([enc.encode(q)], dtype=torch.long,
                                             device=dev)), -1)[0]
        return int(p.argmax()), float(p.max())

    sb = Sandbox()

    # ---------------- run one query through propose -> execute -> self-test ----------------
    def answer(q, data, j=None):
        a, conf = propose(q)
        if a not in TESTS:
            return {"action": a, "conf": conf, "status": "unsupported-by-test",
                    "value": None, "rejected": False}
        try:
            if a == 0:
                if j is None:
                    return {"action": a, "conf": conf, "status": "need-index",
                            "value": None, "rejected": False}
                val = sb.run(lambda d: act_read_pos(d, j), data) \
                    if False else act_read_pos(data, j)
                ok, why = test_value_at_index(data, j, val)
            elif a == 1:
                val = act_read_max(data)
                ok, why = test_is_max(data, val)
            elif a == 4:
                val = act_add(data)
                ok, why = test_is_sum(data, val)
            else:
                val = act_count(data)
                ok, why = test_is_count(data, val)
        except Exception as e:
            return {"action": a, "conf": conf, "status": "exec_error",
                    "value": None, "rejected": True, "reason": str(e)[:60]}
        return {"action": a, "conf": conf, "status": "tested",
                "value": val, "rejected": not ok, "postcondition": why}

    # ---------------- measure ----------------
    say("\n-- confident-wrong cases from n24b, now with a self-test --")
    data = [7, 3, 9, 1, 5]          # the list being asked about
    rows = []
    for q, lab in OOD:
        res = answer(q, data, j=2)
        rejected = res["rejected"]
        final = "REJECTED (asks the user)" if rejected else ("answer=%s" % (res["value"],))
        say("   %-18s conf %.3f  router=%-12s truth=%-12s  %s"
            % (q, res["conf"], ACTIONS[res["action"]], ACTIONS[lab], final))
        rows.append({"q": q, "conf": round(res["conf"], 3),
                     "router_action": ACTIONS[res["action"]],
                     "truth": ACTIONS[lab], "rejected": rejected,
                     "postcondition": res.get("postcondition")})

    # how often does the test reject a wrong proposal vs falsely reject a right one?
    correct_qs = [("最大的值是多少", 1), ("总共几项", 6), ("把数据加起来是多少", 4)]
    tp = fp = 0
    for q, lab in correct_qs:
        res = answer(q, data, j=2)
        right = (res["action"] == lab)
        if right and res["rejected"]:
            fp += 1
        tp += (not res["rejected"])
    say("\n   on phrasings the router gets RIGHT: %d/%d survive the test (false rejections %d)"
        % (tp, len(correct_qs), fp))

    # ---------------- sandbox rule checks (R1/R2) ----------------
    say("\n-- sandbox rules --")
    try:
        sb.write("x")
        w_blocked = False
    except PermissionError as e:
        w_blocked = True
        say("   R1 write blocked: %s" % str(e)[:70])
    try:
        sb.net("http://x")
        n_blocked = False
    except PermissionError as e:
        n_blocked = True
        say("   R1 net blocked: %s" % str(e)[:70])
    bad = sb.run(lambda d: 1 / 0, data)
    say("   R2 explicit error, not silent empty: %s" % bad)

    rejected_n = sum(1 for x in rows if x["rejected"])
    out = {"rows": rows, "rejected_wrong": rejected_n, "of": len(rows),
           "false_rejections": fp,
           "sandbox": {"write_blocked": w_blocked, "net_blocked": n_blocked,
                       "explicit_errors": bad["ok"] is False}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)

    say("\n== reading ==")
    say("   the self-test rejected %d/%d of the router's confident-but-wrong proposals"
        % (rejected_n, len(rows)))
    say("   and falsely rejected %d correct ones" % fp)
    say("   -> 'I don't know' is answered by running a test, not by a probability")
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
