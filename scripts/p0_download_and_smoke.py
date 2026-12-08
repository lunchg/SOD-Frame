"""P0: download official Qwen2.5-0.5B-Instruct to an independent cache, verify, smoke-load.

- endpoint: hf-mirror.com (huggingface.co timed out from this host)
- cache_dir: D:\\SeaCoT\\_hf_cache  (never touches any other project's cache)
- verification: AutoConfig hidden_size=896 / num_hidden_layers=24 / tie_word_embeddings=true
- weight sha256 of the safetensors blob
- smoke: single AutoModelForCausalLM instance, bf16, cuda if available, logits shape
No training, no sea block yet (P1).
"""
import hashlib
import json
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ROOT = r"D:\SeaCoT"
CACHE = os.path.join(ROOT, "_hf_cache")
RUNS = os.path.join(ROOT, "runs")
REPO = "Qwen/Qwen2.5-0.5B-Instruct"
GEN = "2026-11-29 (Asia/Shanghai) P0"


def sha256_file(path, chunk=4 << 20):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            n += len(b)
            h.update(b)
    return h.hexdigest(), n


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)
    import huggingface_hub
    from huggingface_hub import snapshot_download

    report = {
        "generated": GEN,
        "stage": "P0",
        "repo": REPO,
        "endpoint": os.environ["HF_ENDPOINT"],
        "cache_dir": CACHE,
        "huggingface_hub": huggingface_hub.__version__,
        "download": {},
        "config_check": {},
        "weights": {},
        "smoke": {},
        "forbidden_checks": {
            "used_gguf": False,
            "used_llama_cpp": False,
            "used_quantized_format": False,
            "loaded_old_sodm_weights": False,
            "model_instances": 1,
        },
    }

    t0 = time.time()
    local = snapshot_download(
        repo_id=REPO,
        cache_dir=CACHE,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md", "*.model"],
        ignore_patterns=["*.bin", "*.gguf", "*.h5", "*.msgpack", "*.onnx"],
        max_workers=4,
    )
    report["download"] = {
        "local_path": local,
        "seconds": round(time.time() - t0, 2),
        "files": sorted(os.listdir(local)),
    }

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(local, local_files_only=True)
    checks = {
        "architectures": cfg.architectures,
        "model_type": cfg.model_type,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "intermediate_size": cfg.intermediate_size,
        "vocab_size": cfg.vocab_size,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "torch_dtype": str(cfg.dtype) if hasattr(cfg, "dtype") else str(cfg.torch_dtype),
    }
    expect = {"hidden_size": 896, "num_hidden_layers": 24, "tie_word_embeddings": True}
    checks["expected"] = expect
    checks["pass"] = all(checks[k] == v for k, v in expect.items())
    report["config_check"] = checks

    weight_path = os.path.join(local, "model.safetensors")
    digest, nbytes = sha256_file(weight_path)
    report["weights"] = {
        "path": weight_path,
        "realpath": os.path.realpath(weight_path),
        "bytes": nbytes,
        "sha256": digest,
        "is_symlink": os.path.islink(weight_path),
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t1 = time.time()
    model = AutoModelForCausalLM.from_pretrained(local, dtype=torch.bfloat16,
                                                 local_files_only=True).to(device)
    model.eval()
    load_s = round(time.time() - t1, 2)

    tok = AutoTokenizer.from_pretrained(local, local_files_only=True)
    messages = [{"role": "user", "content": "3 加 4 等于多少？"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    with torch.no_grad():
        t2 = time.perf_counter()
        out = model(**enc, use_cache=False)
        if device == "cuda":
            torch.cuda.synchronize()
        fwd_ms = round((time.perf_counter() - t2) * 1000, 2)

    logits = out.logits
    peak = (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
            if device == "cuda" else None)
    report["smoke"] = {
        "device": device,
        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "load_seconds": load_s,
        "input_tokens": int(enc["input_ids"].shape[1]),
        "logits_shape": list(logits.shape),
        "logits_dtype": str(logits.dtype).replace("torch.", ""),
        "logits_finite": bool(torch.isfinite(logits.float()).all()),
        "forward_ms": fwd_ms,
        "gpu_peak_mem_mb": peak,
        "param_count": sum(p.numel() for p in model.parameters()),
        "tokenizer_class": type(tok).__name__,
        "chat_template_present": tok.chat_template is not None,
    }
    report["config_check"]["pass"] = bool(checks["pass"])

    with open(os.path.join(RUNS, "p0_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("local:", local)
    print("config pass:", checks["pass"], {k: checks[k] for k in expect})
    print("weights bytes:", nbytes, "sha256:", digest)
    print("logits:", list(logits.shape), str(logits.dtype), "finite:", report["smoke"]["logits_finite"])
    print("gpu peak MB:", peak, "load s:", load_s, "fwd ms:", fwd_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
