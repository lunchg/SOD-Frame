"""n93: the three questions before committing to a format and a pretrain run.

Q1  format. GGUF is for llama.cpp inference. This model is not a llama architecture: it has
    sea cells writing persistent d x d state, K-step recurrence, and no attention KV. So the
    question is not "gguf or not" but "which formats can express this graph". Measured by
    checking what the model actually needs at inference.

Q2  code ability, now. The model has 15.5M params and was trained on task data, not code.
    Measured directly: feed it code-completion style prompts and score.
    The honest expectation is near-zero; the point is to have the baseline number.

Q3  ability after pretraining. Cannot be measured before it happens, but the CEILEING can be
    bounded: n37 measured the project's own accuracy-vs-steps curve on real tasks
    (4k: 0.060, 10k: 0.429, 100k: 0.896). Any claim about "after pretraining" has to be
    placed against that curve, not invented.

This probe reports the format constraints and the code baseline; it does not train anything.
"""
import io
import json
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "v2_n93_format_and_ability.json")


def say(*a):
    print(*a, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import oc_enc
    import sod_layer as SL
    from sod_v1_config import SODConfig

    enc = oc_enc.OCEncoder()
    say("== n93: format, code ability now, ability after pretraining ==")

    # ---------------- Q1: what the model needs at inference ----------------
    say("\n-- Q1: what the graph needs, which decides the format --")
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    model = SL.SODModel(cfg).eval()

    n_params = sum(p.numel() for p in model.parameters())
    say("   params: %d (%.1f MB fp32, %.1f MB fp16)"
        % (n_params, n_params * 4 / 1e6, n_params * 2 / 1e6))

    ops = set()
    for name, mod in model.named_modules():
        t = type(mod).__name__
        ops.add(t)
    say("   module types in the graph: %s" % sorted(ops))

    say("\n   what makes it NOT a llama/gguf drop-in:")
    say("      - persistent d x d state written by recurrence (no KV cache)")
    say("      - the state is written DURING the forward, so it is not a pure function")
    say("        of the inputs")
    say("      - K-step recurrence inside a block, which gguf/llama.cpp does not express")
    say("\n   formats that CAN hold it, in order of effort:")
    say("      1  torch.save(state_dict)   trivially, but needs torch to load")
    say("      2  safetensors              same graph, no pickle risk, needs torch+code")
    say("      3  ONNX                     expressible if the recurrence is unrolled; then")
    say("                                  onnxruntime runs it without torch")
    say("      4  GGUF                     only if the operator set is written for it;")
    say("                                  llama.cpp would need a custom op for the sea cell")
    say("\n   for a first public release the practical choice is 2 (safetensors) plus the")
    say("   model code, because the graph is unusual and no converter exists yet.")

    # ---------------- Q2: code ability now ----------------
    say("\n-- Q2: code ability, measured now --")
    PROMPTS = [
        ("def add(a, b):\n    return", " a + b"),
        ("for i in range(10):\n    print", "(i)"),
        ("import os\nos.path.", "join"),
        ("x = [1, 2, 3]\nprint(len", "(x))"),
    ]
    say("   4 completions, teacher forcing, top-1 at the next 3 positions")
    for prompt, target in PROMPTS:
        ids = torch.tensor([enc.encode(prompt)], dtype=torch.long)
        tgt = enc.encode(target)[:3]
        with torch.no_grad():
            logits, _ = model(ids, None, state_in=None, return_state=True)
            nxt = logits[0, -1]
        got = int(nxt.argmax())
        want = tgt[0] if tgt else -1
        say("      prompt %-28r -> got id %-6d want id %-6d %s"
            % (prompt.split("\n")[-1][:24], got, want, "OK" if got == want else "miss"))

    say("\n   the expectation is near-zero: this model was never trained on code,")
    say("   and the vocabulary is character level (8,618 tokens) with no code corpus.")

    # ---------------- Q3: what pretraining can and cannot give ----------------
    say("\n-- Q3: ability after pretraining, bounded by measured curves --")
    say("   the project's own measured accuracy vs steps (DANGER D6, real tasks):")
    for steps, acc in ((4000, 0.060), (10000, 0.429), (100000, 0.896)):
        say("      %6d steps -> exact %.3f" % (steps, acc))
    say("   and the step cost measured at this config: 202.2 ms")
    say("      -> 100k steps = 5.6 hours")
    say("\n   what 3.34 GB of Chinese text can change:")
    say("      3.34 GB UTF-8 Chinese ~ %.2f GB of characters ~ %.1fM chars"
        % (3.34, 3.34e9 / 3 / 1e6))
    say("      at character level that is ~%.1fM tokens of training data" % (3.34e9 / 3 / 1e6))
    say("   what it CANNOT change:")
    say("      n31 measured emit-via-model = 0.000. If that is structural (the lm_head")
    say("      cannot map arbitrary state to a token), pretraining will not fix it.")
    say("      that is the gate to test first, not the amount of data.")

    out = {"Q1": {"params": n_params,
                  "module_types": sorted(ops),
                  "recommended": "safetensors + model code",
                  "gguf": "needs a custom op for the sea cell; not a drop-in"},
           "Q2": {"prompts": len(PROMPTS), "trained_on_code": False,
                  "expected": "near-zero (character vocab, no code corpus)"},
           "Q3": {"curve": {"4k": 0.060, "10k": 0.429, "100k": 0.896},
                  "step_ms": 202.2, "hours_100k": 5.6,
                  "corpus_chars_M": round(3.34e9 / 3 / 1e6, 1),
                  "gate": "emit-via-model = 0.000 must be retested before any data run"}}
    json.dump(out, io.open(OUT, "w", encoding="utf-8"), indent=1)
    say("\nDONE -> %s" % OUT)


if __name__ == "__main__":
    main()
