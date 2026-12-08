# -*- coding: utf-8 -*-
"""n171 step 1+2: load ckpt_n152_refuse.pt into the 8801-vocab model and prove the load took
effect on a template whose answer is on record as 1.000.

Why the row-wise migration matters: ckpt_n152 was trained under vocab 8623 and the current
encoder is 8801 (the CORPUS_APPEND added 178 rows, appended last, so ids 0..8622 keep their
meaning). The embedding and lm_head therefore need the first 8623 rows copied and the rest
left at init. Every other tensor must match shape exactly; a skipped tensor is reported, not
silently ignored, because a partially-loaded model still runs and still produces numbers.
"""
import io
import os
import sys

import torch

ROOT = r"D:\SeaCoT"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CKPT = os.path.join(ROOT, "runs", "ckpt_n152_refuse.pt")
OUT = os.path.join(ROOT, "runs", "_n171_loadcheck.log")
_buf = io.open(OUT, "w", encoding="utf-8", newline="\n")


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    _buf.write(line + "\n")
    _buf.flush()


def build(enc, seed=0):
    import determinism as D
    from sod_v1_config import SODConfig
    import sod_layer as SL
    D.seed_everything(seed)
    cfg = SODConfig(vocab_size=len(enc), grad_checkpoint=False, d_model=384,
                    n_layers=6, n_heads=6, d_state=64, slots=4, K=4, sea_every_n=3)
    for k, v in (("sea_all", True), ("matrix_sea", True), ("write_mode", "inst"),
                 ("persist_state", True), ("affine_state", True), ("causal_write", True)):
        setattr(cfg, k, v)
    cfg.wo_r_zero_init = False
    return SL.SODModel(cfg).cuda(), cfg


def load_pretrained(model, path, log):
    blob = torch.load(path, map_location="cuda", weights_only=False)
    sd = blob.get("model", blob)
    cur = model.state_dict()
    migrated, exact, skipped = [], 0, []
    for k, v in sd.items():
        if k not in cur:
            skipped.append((k, "absent"))
            continue
        if cur[k].shape == v.shape:
            cur[k] = v.to(cur[k].dtype)
            exact += 1
        elif v.dim() == 2 and cur[k].dim() == 2 and cur[k].shape[1] == v.shape[1]:
            n = min(cur[k].shape[0], v.shape[0])
            cur[k][:n] = v[:n].to(cur[k].dtype)
            migrated.append((k, n, cur[k].shape[0]))
        else:
            skipped.append((k, "%s vs %s" % (tuple(v.shape), tuple(cur[k].shape))))
    model.load_state_dict(cur, strict=False)
    log("loaded %s (steps %s, vocab %s)" % (os.path.basename(path), blob.get("steps"),
                                            blob.get("vocab")))
    log("   tensors copied exactly: %d" % exact)
    log("   tensors migrated row-wise (vocab grew): %s"
        % ", ".join("%s %d/%d" % t for t in migrated) or "none")
    log("   tensors skipped: %s" % (skipped[:6] if skipped else "none"))
    return blob


@torch.no_grad()
def gen(model, prompt_ids, n=8, T=256):
    cur = list(prompt_ids)
    out = []
    for _ in range(n):
        x = torch.tensor([cur[-T:]], device="cuda")
        lg, _ = model(x, None, state_in=None, return_state=True)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        cur.append(nxt)
    return out


def main():
    import determinism as D
    import oc_enc
    enc = oc_enc.OCEncoder()
    D.make_deterministic(warn_only=True)
    log("vocab %d | ckpt %s" % (len(enc), CKPT))

    # ---- 1. load ---------------------------------------------------------------
    model, cfg = build(enc)
    first_before = float(next(model.parameters()).flatten()[0])
    load_pretrained(model, CKPT, log)
    model.eval()
    first_after = float(next(model.parameters()).flatten()[0])
    log("first weight: init %.4f -> after load %.4f %s"
        % (first_before, first_after,
           "(CHANGED, load took effect)" if abs(first_before - first_after) > 1e-9
           else "(UNCHANGED -- load did nothing)"))

    # ---- 2. sanity on the known-1.000 training template --------------------------
    # training frame + ask phrasing from mixed_corpus, answer carries <ans> marker
    cases = [
        ("邝先生住在城西的老棉纺厂家属院，门牌号是1234。", "邝先生", "1234"),
        ("郇医生住在南门外的旧粮站宿舍，门牌号是4796。", "郇医生", "4796"),
        ("訾老师住在河东的第三机械厂区，门牌号是8912。", "訾老师", "8912"),
        ("嵇会计住在城西的老棉纺厂家属院，门牌号是2048。", "嵇会计", "2048"),
        ("仝经理住在南门外的旧粮站宿舍，门牌号是6666。", "仝经理", "6666"),
        ("芮工程师住在河东的第三机械厂区，门牌号是3141。", "芮工程师", "3141"),
    ]
    MARK = enc.encode("<ans>")
    hits = 0
    for body, name, want in cases:
        prompt = body + "<ask>请问%s住在哪里，门牌号是<ans>" % name
        g = gen(model, enc.encode(prompt), 6)
        got = enc.decode(g).split("。")[0]
        ok = int(got == want)
        hits += ok
        log("   want %-6s got %-10r ok=%d   (prompt %d tokens)"
            % (want, got, ok, len(enc.encode(prompt))))
    log("\nSANITY on the known-1.000 template: %d/%d" % (hits, len(cases)))

    # ---- 3. what the loss should look like ---------------------------------------
    # one teacher-forced pass over a training-style sentence, so "first-step loss ~9" from
    # the from-scratch runs can be compared against a model that knows the language
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
    text = cases[0][0] + "<ask>请问%s住在哪里，门牌号是<ans>%s" % (cases[0][1], cases[0][2])
    ids = enc.encode(text)
    x = torch.tensor([ids[:-1]], device="cuda")
    y = torch.tensor([ids[1:]], device="cuda")
    with torch.no_grad():
        lg, _ = model(x, None, state_in=None, return_state=True)
        loss = float(ce(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)))
    log("teacher-forced CE on one training-style sentence: %.4f" % loss)
    log("   (from-scratch runs started at 9.19; a language-capable model is far lower)")

    verdict = ("LOAD OK and the model reproduces the template" if hits == len(cases)
               else ("LOAD OK but the template is NOT reproduced (%d/%d) -- do not train"
                     % (hits, len(cases))))
    log("\nVERDICT: %s" % verdict)
    log("DONE -> %s" % OUT)


if __name__ == "__main__":
    main()
