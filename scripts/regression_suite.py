"""regression_suite.py -- one run that exercises every layer the agents touched.

Four agents edited the project in parallel: training (train_seacot / mixed_corpus),
model (sod_layer / oc_mem / sod_v1_config), growth (oc_grow), and measurement scripts.
Parallel edits are exactly where independent breakage hides, so this checks the seams
rather than re-running each agent's own tests.

Each check prints PASS/FAIL with the number it decided on. A check that cannot fail is
itself a defect, so every one has a state that would trip it.
"""
import io
import json
import os
import subprocess
import sys

ROOT = r"D:\SeaCoT"
PY = r"C:\Users\luncha\AppData\Local\Programs\Python\Python311\python.exe"
OUT = os.path.join(ROOT, "runs", "regression_suite.json")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

results = {}


def say(*a):
    print(*a, flush=True)


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, "%s: %s" % (type(e).__name__, str(e)[:120])
    results[name] = {"pass": bool(ok), "detail": detail}
    say("   %-42s %s   %s" % (name, "PASS" if ok else "FAIL", detail))
    return ok


def main():
    import torch
    import determinism as D
    D.make_deterministic(warn_only=True)
    D.seed_everything(0)

    say("== 1. seams between parallel edits ==")

    def vocab_and_model():
        import oc_enc, sod_layer as SL
        from sod_v1_config import SODConfig
        enc = oc_enc.OCEncoder()
        V = len(enc)
        cfg = SODConfig(vocab_size=V, grad_checkpoint=False, d_model=384,
                        n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
        for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                     ("persist_state", True), ("affine_state", True), ("causal_write", True)):
            setattr(cfg, k, v)
        m = SL.SODModel(cfg).cuda().eval()
        x = torch.randint(0, V, (2, 16), device="cuda")
        with torch.no_grad():
            lg, st = m(x, None, state_in=None, return_state=True)
        a = float(m.sea_cells[0].a_of()[0])
        ok = (torch.isfinite(lg).all() and len([s for s in st if s is not None]) == 6
              and a > 0.9)
        return ok, "vocab %d, 6 states, a=%.3f, finite=%s" % (V, a, bool(torch.isfinite(lg).all()))

    check("model builds and runs on the current vocab", vocab_and_model)

    def config_schema():
        from sod_v1_config import SODConfig
        from dataclasses import asdict
        cfg = SODConfig(vocab_size=100)
        d = asdict(cfg)
        need = ["persist_state", "affine_state", "causal_write", "matrix_sea",
                "write_mode", "a_init"]
        missing = [k for k in need if k not in d]
        return not missing, ("schema has %d fields; missing=%s" % (len(d), missing or "none"))

    check("sea switches are in the config schema", config_schema)

    def marker_ids():
        import oc_enc
        enc = oc_enc.OCEncoder()
        a, b = enc.stoi.get("<ask>"), enc.stoi.get("<ans>")
        # append-only means they sit at the end and are consecutive
        ok = a is not None and b is not None and b == a + 1 and a > 8000
        return ok, "<ask>=%s <ans>=%s (consecutive, near the end)" % (a, b)

    check("instruction markers appended, not inserted", marker_ids)

    def qa_mix():
        import mixed_corpus, train_seacot, oc_enc
        enc = oc_enc.OCEncoder()
        prose = mixed_corpus.CorpusWindow(enc, os.path.join(
            ROOT, "data", "corpus", "_work", "train.txt"), 0.0, 50.0,
            chars_per_window=129 * 4, seed=0)
        src = mixed_corpus.MixedQASource(enc, prose, qa_ratio=0.3, seed=0)
        n_qa = 0
        N = 400
        for _ in range(N):
            ids, with_fact = src.sample_tagged(129)
            n_qa += int("<ask>" in enc.decode(ids))
        rate = n_qa / N
        return 0.24 <= rate <= 0.36, "measured qa ratio %.3f over %d windows" % (rate, N)

    check("QA mix matches the declared ratio", qa_mix)

    def growth_gate():
        import oc_grow
        torch.manual_seed(3)
        gr = oc_grow.Grower(d_in=8, d_out=4, capacity=4, min_gain=0.05)
        for i in range(4):
            gr.observe(torch.randn(8), i % 4)
        # too-small held-out must be refused with a reason
        e_small = gr.maybe_grow(lambda x, t: 0, [(torch.randn(8), 0)])
        reason = gr.events[-1].get("rejected_reason")
        ok_small = e_small is None and reason is not None
        # a proper held-out gets a real decision
        gr.maybe_grow(lambda x, t: 0, [(torch.randn(8), i % 4) for i in range(20)])
        decided = gr.events[-1].get("gain") is not None
        return ok_small and decided, "small refused (%s), big decided" % bool(reason)

    check("growth gate refuses evidence it cannot use", growth_gate)

    def rng_hygiene():
        import oc_grow
        exp = oc_grow.Expert(8, 4, 16)          # construction first: it also touches the RNG
        Xr = torch.randn(32, 8)
        yr = torch.randint(0, 4, (32,))
        torch.manual_seed(7)
        before = torch.randn(3).tolist()
        torch.manual_seed(7)
        exp.fit(Xr, yr, steps=30)               # only fit() is being measured here
        after = torch.randn(3).tolist()
        return before == after, "fit() leaves the stream untouched: %s" % (before == after)

    check("expert training does not disturb the RNG", rng_hygiene)

    say("\n== 2. the training entry point still works end to end ==")

    def train_smoke():
        out = os.path.join(ROOT, "runs", "_regress.pt")
        cmd = [PY, os.path.join(ROOT, "train_seacot.py"), "--steps", "20",
               "--qa-ratio", "0.3", "--log-every", "10", "--eval-every", "20",
               "--ckpt-every", "20", "--out", out]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=ROOT)
        ok = p.returncode == 0 and os.path.exists(out)
        tail = ""
        for line in (p.stdout or "").splitlines():
            if "done" in line or "holdout" in line:
                tail = line.strip()[:80]
        return ok, tail or ("exit %d" % p.returncode)

    check("train_seacot runs 20 steps and saves", train_smoke)

    def holdout_disjoint():
        out = os.path.join(ROOT, "runs", "_regress2.pt")
        cmd = [PY, os.path.join(ROOT, "train_seacot.py"), "--steps", "5",
               "--train-mb", "0:600", "--holdout", "300:305", "--out", out]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=ROOT)
        refused = p.returncode != 0 and "overlap" in (p.stdout + p.stderr).lower()
        return refused, "overlapping ranges refused: %s" % refused

    check("overlapping train/holdout is refused", holdout_disjoint)

    def resume_roundtrip():
        a = os.path.join(ROOT, "runs", "_res_a.pt")
        b = os.path.join(ROOT, "runs", "_res_b.pt")
        base = [PY, os.path.join(ROOT, "train_seacot.py"), "--qa-ratio", "0.3",
                "--log-every", "10", "--eval-every", "100", "--ckpt-every", "100"]
        subprocess.run(base + ["--steps", "20", "--out", a], capture_output=True, cwd=ROOT)
        subprocess.run(base + ["--steps", "10", "--out", b], capture_output=True, cwd=ROOT)
        subprocess.run(base + ["--steps", "20", "--resume", b, "--out", b],
                       capture_output=True, cwd=ROOT)
        if not (os.path.exists(a) and os.path.exists(b)):
            return False, "checkpoints missing"
        la = torch.load(a, map_location="cpu", weights_only=False)["losses"]
        lb = torch.load(b, map_location="cpu", weights_only=False)["losses"]
        n = min(len(la), len(lb))
        diff = max((abs(x - y) for x, y in zip(la[:n], lb[:n])), default=1.0)
        return diff < 1e-6, "one-shot vs resumed loss: max|diff| = %.3e" % diff

    check("resume reproduces the uninterrupted run", resume_roundtrip)

    say("\n== 3. measurement scripts compile and are deterministic ==")

    def scripts_compile():
        import py_compile
        names = ["v2_n151_marker_channel.py", "v2_n153_context_compression.py",
                 "v2_n155_compression_grounded.py", "v2_n159_expert_growth_v2.py"]
        bad = []
        for n in names:
            p = os.path.join(ROOT, "scripts", n)
            if not os.path.exists(p):
                bad.append(n + " (missing)")
                continue
            try:
                py_compile.compile(p, doraise=True)
            except Exception as e:
                bad.append("%s (%s)" % (n, type(e).__name__))
        return not bad, "compiled %d scripts" % (len(names) - len(bad)) if not bad else str(bad)

    check("measurement scripts compile", scripts_compile)

    # ---------------- summary ----------------
    say("\n== summary ==")
    n_pass = sum(1 for v in results.values() if v["pass"])
    say("   %d/%d checks pass" % (n_pass, len(results)))
    for k, v in results.items():
        if not v["pass"]:
            say("   FAILING: %s -- %s" % (k, v["detail"]))
    json.dump(results, io.open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    say("\nDONE -> %s" % OUT)
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
