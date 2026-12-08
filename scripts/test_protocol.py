"""SOD V2.0 · protocol acceptance tests: L0-L5 + L7 (L6 = mock, not a gate).

Each L-item is exactly one assert.  The server is started once, in-process, on a free
port (real HTTP + real SSE), and torn down at the end.

Run:
    python test_protocol.py
    python test_protocol.py --ckpt D:\\SeaCoT\\runs\\ckpt_p5d3c10_G4800.pt --evidence out.json

The file is dependency-light on purpose: no pytest needed (the local env has none), the
functions are plain `test_*` callables so a pytest collector would still pick them up.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time

import httpx

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
DEFAULT_CKPT = os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt")

# prompts the model was actually trained on (character-level task data)
P1 = "计算 43 - 31。减法结果可能为负，负数带负号。只输出数字。"
P2 = "列表初始为 [4,5,4]。删除第 3 个元素。输出操作后的完整列表，元素用逗号分隔，例如 3,7,1 或 3,7,1,5。"
P3 = "两个计数器 A 和 B 的初始值分别是 27 和 24。执行以下两步操作：第一步，A 减 2；第二步，B 加 2。最后 A 和 B 分别是多少？只输出两个数字，用逗号分隔（A,B）。"

_state: dict = {"base": None, "server": None, "thread": None, "client": None}


# ---------------------------------------------------------------- server bootstrap
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def ensure_server(ckpt: str = DEFAULT_CKPT, timeout: float = 90.0) -> str:
    if _state["base"]:
        return _state["base"]
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import uvicorn
    from sod_server import create_app

    port = _free_port()
    app = create_app(ckpt, "cuda")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                            lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = "http://127.0.0.1:%d" % port
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(base + "/v1/models", timeout=1.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:                                                   # pragma: no cover
        raise RuntimeError("server did not come up in %.0fs" % timeout)
    _state.update({"base": base, "server": server, "thread": thread,
                   "client": httpx.Client(base_url=base, timeout=120.0)})
    return base


def stop_server():
    if _state.get("server"):
        _state["server"].should_exit = True
        if _state.get("thread"):
            _state["thread"].join(timeout=10)
        _state.update({"base": None, "server": None, "thread": None, "client": None})


def client() -> httpx.Client:
    ensure_server()
    return _state["client"]


def chat(payload: dict) -> httpx.Response:
    body = {"model": "sod-0.25oc-v2", "max_tokens": 24, "temperature": 0.0}
    body.update(payload)
    return client().post("/v1/chat/completions", json=body)


def sse_chunks(resp: httpx.Response):
    """Parse an OpenAI-style SSE body into a list of JSON objects (or the str '[DONE]')."""
    out = []
    for line in resp.iter_lines():
        if not line:
            continue
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            out.append("[DONE]")
            continue
        out.append(json.loads(data))          # raises if a chunk is not valid JSON
    return out


# ---------------------------------------------------------------- helpers
def _apply_stop(text: str, stops) -> str:
    """Same cut rule the server uses (kept local so the test has no torch import)."""
    cut = len(text)
    for s in stops:
        if s:
            i = text.find(s)
            if i != -1:
                cut = min(cut, i)
    return text[:cut]


# ---------------------------------------------------------------- L0
def test_l0_non_streaming_chat():
    """L0: 200 + valid JSON + choices[0].message.content non-empty."""
    r = chat({"messages": [{"role": "user", "content": P1}]})
    payload = r.json()
    assert (r.status_code == 200 and payload["object"] == "chat.completion"
            and payload["choices"][0]["message"]["content"].strip()), \
        "L0 failed: %s %s" % (r.status_code, r.text[:300])
    return {"status": r.status_code, "id": payload["id"],
            "content": payload["choices"][0]["message"]["content"],
            "finish_reason": payload["choices"][0]["finish_reason"],
            "usage": payload.get("usage"), "x_sod_timing": payload.get("x_sod_timing")}


# ---------------------------------------------------------------- L1
def test_l1_streaming_sse():
    """L1: every chunk is valid JSON, ends with data: [DONE], chunk count >= 1."""
    r = chat({"messages": [{"role": "user", "content": P1}], "stream": True,
              "max_tokens": 8})
    chunks = sse_chunks(r)
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks
                      if c != "[DONE]")
    assert (r.status_code == 200 and chunks and chunks[-1] == "[DONE]"
            and len(chunks) >= 2 and content), \
        "L1 failed: status=%s chunks=%d tail=%r content=%r" % (
            r.status_code, len(chunks), chunks[-1] if chunks else None, content)
    return {"status": r.status_code, "chunk_count": len(chunks),
            "first_chunk": chunks[0], "tail_chunk": chunks[-2] if len(chunks) > 1 else None,
            "content": content, "ends_with_done": chunks[-1] == "[DONE]"}


# ---------------------------------------------------------------- L2
def test_l2_three_round_history():
    """L2: 3 rounds of messages, state kept by recompute; round 3 answers normally."""
    msgs = [{"role": "user", "content": P1}]
    rounds = []
    for i in range(2):                                  # rounds 1 -> 2
        r = chat({"messages": msgs, "max_tokens": 16})
        assert r.status_code == 200
        answer = r.json()["choices"][0]["message"]["content"]
        rounds.append({"round": i + 1, "prompt_tokens": r.json()["usage"]["prompt_tokens"],
                       "answer": answer})
        msgs = msgs + [{"role": "assistant", "content": answer},
                       {"role": "user", "content": P2 if i == 0 else P3}]
    r3 = chat({"messages": msgs, "max_tokens": 16})
    c3 = r3.json()["choices"][0]["message"]["content"] if r3.status_code == 200 else ""
    assert (r3.status_code == 200 and c3.strip()), \
        "L2 failed: round 3 status=%s content=%r" % (r3.status_code, c3)
    return {"rounds": rounds + [{"round": 3, "prompt_tokens": r3.json()["usage"]
                                 ["prompt_tokens"], "answer": c3}],
            "n_messages": len(msgs)}


# ---------------------------------------------------------------- L3
def test_l3_invalid_requests():
    """L3: over-long input / temperature=5 / max_tokens=0 -> 400 + error.type."""
    long_prompt = "计算 " + "1 + " * 900 + "1。"
    cases = [
        ("overlong_input", {"messages": [{"role": "user", "content": long_prompt}]}),
        ("temperature=5", {"messages": [{"role": "user", "content": P1}], "temperature": 5}),
        ("max_tokens=0", {"messages": [{"role": "user", "content": P1}], "max_tokens": 0}),
    ]
    results = [chat(c) for _, c in cases]
    body = [r.json() for r in results]
    assert all(r.status_code == 400 and isinstance(b.get("error", {}).get("type"), str)
               for r, b in zip(results, body)), \
        "L3 failed: %s" % [(r.status_code, r.text[:120]) for r in results]
    return {"cases": [{"case": name, "status": r.status_code,
                       "error_type": b["error"]["type"],
                       "error_code": b["error"].get("code"),
                       "message": b["error"]["message"]}
                      for (name, _), r, b in zip(cases, results, body)]}


# ---------------------------------------------------------------- L4
def test_l4_usage_and_tokenizer_header():
    """L4: prompt/completion tokens non-zero + response header X-Tokenizer."""
    r = chat({"messages": [{"role": "user", "content": P1}], "max_tokens": 16})
    usage = r.json().get("usage", {})
    assert (r.headers.get("x-tokenizer") == "sod-char-108"
            and usage.get("prompt_tokens", 0) > 0
            and usage.get("completion_tokens", 0) > 0), \
        "L4 failed: header=%r usage=%r" % (r.headers.get("x-tokenizer"), usage)
    return {"x_tokenizer": r.headers.get("x-tokenizer"), "usage": usage,
            "note": "字符级 108 词表计数，与 tiktoken 不可比（见 PROTOCOL.md）"}


# ---------------------------------------------------------------- L5
def test_l5_stop_sequence():
    """L5: stop=["\\n"] -> output cut at the first newline, finish_reason='stop'."""
    r = chat({"messages": [{"role": "user", "content": P1}], "stop": ["\n"],
              "max_tokens": 24})
    ch = r.json()["choices"][0]
    assert ("\n" not in ch["message"]["content"]) and ch["finish_reason"] == "stop", \
        "L5 failed: content=%r finish=%r" % (ch["message"]["content"],
                                             ch["finish_reason"])
    # supplementary: the truncation path itself, on a synthetic string containing '\n'
    truncated = _apply_stop("abc\ndef", ["\n"])
    return {"content": ch["message"]["content"], "finish_reason": ch["finish_reason"],
            "synthetic_truncation": {"in": "abc\\ndef", "out": truncated,
                                     "ok": truncated == "abc"}}


# ---------------------------------------------------------------- L6 (mock, not a gate)
def test_l6_tool_call_mock_format():
    """L6 (mock only): tools present -> well-formed tool_calls, no semantics."""
    r = chat({"messages": [{"role": "user", "content": P1}],
              "tools": [{"type": "function",
                         "function": {"name": "calc", "parameters": {"type": "object"}}}]})
    msg = r.json()["choices"][0]["message"]
    assert (msg.get("tool_calls") and msg["tool_calls"][0]["type"] == "function"
            and msg["tool_calls"][0]["function"]["name"] == "calc"), \
        "L6 mock failed: %r" % (msg,)
    return {"mock": True, "finish_reason": r.json()["choices"][0]["finish_reason"],
            "tool_calls": msg["tool_calls"], "flag": r.json().get("x_sod_mock")}


# ---------------------------------------------------------------- L7
def test_l7_four_concurrent_no_crosstalk():
    """L7: 4 concurrent requests -> serial queue, each answer identical to its solo run."""
    prompts = [P1, P2, P3, "计算 7 + 8。只输出数字。"]
    solo = [chat({"messages": [{"role": "user", "content": p}], "max_tokens": 16}).json()
            ["choices"][0]["message"]["content"] for p in prompts]

    c = client()
    out = [None] * len(prompts)
    errors = []

    def one(i):
        try:
            r = c.post("/v1/chat/completions",
                       json={"model": "sod-0.25oc-v2", "max_tokens": 16,
                             "temperature": 0.0,
                             "messages": [{"role": "user", "content": prompts[i]}]},
                       timeout=180.0)
            out[i] = (r.status_code, r.json()["choices"][0]["message"]["content"])
        except Exception as exc:                     # pragma: no cover
            errors.append("req%d: %r" % (i, exc))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=180)

    assert (not errors and all(s == 200 for s, _ in out)
            and [x for _, x in out] == solo), \
        "L7 failed: errors=%r status=%r\nsolo=%r\nconcurrent=%r" % (
            errors, [s for s, _ in out], solo, [x for _, x in out])
    return {"prompts": prompts, "solo": solo,
            "concurrent": [x for _, x in out],
            "status": [s for s, _ in out],
            "identical_to_solo": [x for _, x in out] == solo,
            "serialised_by": "asyncio.Lock around SodEngine.generate"}


# ---------------------------------------------------------------- extra (not an L item)
def test_anthropic_messages_basic():
    """Phase-2 layer: /v1/messages returns a well-formed Anthropic message."""
    r = client().post("/v1/messages", json={
        "model": "sod-0.25oc-v2", "max_tokens": 16,
        "messages": [{"role": "user", "content": P1}]})
    b = r.json()
    assert (r.status_code == 200 and b["type"] == "message"
            and b["content"][0]["type"] == "text"
            and b["usage"]["input_tokens"] > 0), "messages failed: %s" % r.text[:200]
    return {"status": r.status_code, "content": b["content"][0]["text"],
            "stop_reason": b["stop_reason"], "usage": b["usage"]}


GATED = [("L0", test_l0_non_streaming_chat), ("L1", test_l1_streaming_sse),
         ("L2", test_l2_three_round_history), ("L3", test_l3_invalid_requests),
         ("L4", test_l4_usage_and_tokenizer_header), ("L5", test_l5_stop_sequence),
         ("L7", test_l7_four_concurrent_no_crosstalk)]
EXTRA = [("L6(mock)", test_l6_tool_call_mock_format),
         ("messages", test_anthropic_messages_basic)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--evidence", default=None,
                    help="write per-layer acceptance evidence as JSON here")
    args = ap.parse_args()
    ensure_server(args.ckpt)
    rows, failed = [], 0
    evidence = {"ckpt": os.path.basename(args.ckpt), "server_version": "2.0.0",
                "tokenizer": "sod-char-108", "base_url": _state["base"], "layers": {}}
    try:
        for name, fn in GATED + EXTRA:
            t0 = time.time()
            try:
                ev = fn()
                rows.append((name, "PASS", time.time() - t0, ""))
                evidence["layers"][name] = {"status": "PASS",
                                            "sec": round(time.time() - t0, 3),
                                            "evidence": ev}
            except AssertionError as exc:
                failed += 1
                rows.append((name, "FAIL", time.time() - t0, str(exc)[:400]))
                evidence["layers"][name] = {"status": "FAIL", "detail": str(exc)[:800]}
            except Exception as exc:                  # pragma: no cover
                failed += 1
                rows.append((name, "ERROR", time.time() - t0, repr(exc)[:400]))
                evidence["layers"][name] = {"status": "ERROR", "detail": repr(exc)[:800]}
    finally:
        stop_server()
    print("\n%-12s %-6s %8s  %s" % ("layer", "result", "sec", "detail"))
    for name, res, dt, detail in rows:
        print("%-12s %-6s %8.2f  %s" % (name, res, dt, detail))
    gates_failed = [r for r in rows[:len(GATED)] if r[1] != "PASS"]
    evidence["summary"] = {"gated_passed": len(GATED) - len(gates_failed),
                           "gated_total": len(GATED),
                           "gate_pass": not gates_failed,
                           "extras": {r[0]: r[1] for r in rows[len(GATED):]}}
    print("\nL0-L5+L7 必过：%s（%d/%d 通过）"
          % ("PASS" if not gates_failed else "FAIL",
             len(GATED) - len(gates_failed), len(GATED)))
    if args.evidence:
        with open(args.evidence, "w", encoding="utf-8") as f:
            json.dump(evidence, f, ensure_ascii=False, indent=2)
        print("evidence ->", args.evidence)
    return 0 if not gates_failed else 1


if __name__ == "__main__":
    sys.exit(main())
