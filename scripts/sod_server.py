"""SOD V2.0 · OpenAI-compatible protocol server (FastAPI).

Serves the character-level SOD 0.25OC model with a PyTorch-native forward
(no KV cache, no paged attention, no continuous batching — V2.0 explicitly does not
need throughput; L7 only requires that 4 concurrent requests are queued serially and
never share state).

Endpoints
    GET  /v1/models                 OpenAI-style model list
    POST /v1/chat/completions       OpenAI-style chat (non-stream + SSE stream)
    POST /v1/messages               Anthropic Messages layer (basic; L3-L7 not covered)

Protocol policies (see PROTOCOL.md)
    * multi-turn  : recompute strategy — every turn re-prefills the whole message list,
                    no cached state.  First-token latency therefore grows linearly with
                    the number of turns.
    * token count : character-level 108-token vocabulary; responses carry
                    `X-Tokenizer: sod-char-108`.  It is NOT tiktoken-compatible and does
                    not pretend to be.
    * latency log : `prefill_ms` and `first_token_ms` are logged separately.  The first
                    token includes the K-step sea recurrence inside SODModel.forward.

Run:
    python sod_server.py --ckpt D:\\SeaCoT\\runs\\ckpt_p5d3c10_G4800.pt --port 8000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Union

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = r"D:\SeaCoT"
RUNS = os.path.join(ROOT, "runs")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

MODEL_NAME = "sod-0.25oc-v2"
TOKENIZER_NAME = "sod-char-108"
SERVER_VERSION = "2.0.0"
MAX_PROMPT_TOKENS = 768          # trained on <=384; 768 leaves room and still rejects junk
DEFAULT_MAX_TOKENS = 64

# Template layer (demo only, NOT model output).  Marked with `x_sod_template: greeting`.
GREETING_PATTERNS = ["你好", "hi", "hello", "在吗", "嗨"]
GREETING_MAX_LEN = 10
GREETING_TEXT = ("你好，我是 SOD V1.0 DT，一个正在验证中的代码辅助模型。"
                 "目前支持简单的算术和状态跟踪，完整对话能力还在训练中。")

log = logging.getLogger("sod-server")


# ---------------------------------------------------------------- tokenizer
class SodTokenizer:
    """Character-level 108-token vocabulary (same file the model was trained with)."""

    name = TOKENIZER_NAME

    def __init__(self, path: Optional[str] = None):
        path = path or os.path.join(RUNS, "sod_v1_vocab.json")
        data = json.load(open(path, encoding="utf-8"))
        self.tokens: List[str] = data["tokens"]
        self.stoi = {t: i for i, t in enumerate(self.tokens)}
        self.pad_id = self.stoi.get("<PAD>", 0)
        self.bos_id = self.stoi.get("<BOS>", 1)
        self.eos_id = self.stoi.get("<EOS>", 2)
        self.unk_id = self.stoi.get("<UNK>", 3)

    def encode(self, text: str) -> List[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: List[int]) -> str:
        """Decode ids to text.  <PAD>/<BOS>/<EOS> are dropped; <UNK> renders as '?' so a
        generated UNK still produces visible output (documented in PROTOCOL.md)."""
        out = []
        for i in ids:
            if i in (self.pad_id, self.bos_id, self.eos_id):
                continue
            if i == self.unk_id:
                out.append("?")
            elif 0 <= i < len(self.tokens):
                out.append(self.tokens[i])
            else:
                out.append("?")
        return "".join(out)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)


# ---------------------------------------------------------------- model holder
class SodEngine:
    """Single model instance; inference is serialised by an asyncio lock (L7)."""

    def __init__(self, ckpt: str, device: str = "cuda"):
        from sod_v1_config import SODConfig
        from sod_layer import SODModel

        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        allowed = set(SODConfig.__dataclass_fields__)
        cfg = SODConfig(**{k: v for k, v in ck["cfg"].items() if k in allowed})
        self.cfg = cfg
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.model = SODModel(cfg).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.tok = SodTokenizer()
        assert cfg.vocab_size == self.tok.vocab_size, (
            "checkpoint vocab %d != tokenizer vocab %d" % (cfg.vocab_size, self.tok.vocab_size))
        self.ckpt = ckpt
        self.ckpt_step = ck.get("step")
        self.lock = asyncio.Lock()
        log.info("loaded %s (step %s, params %.2fM) on %s", os.path.basename(ckpt),
                 self.ckpt_step, sum(p.numel() for p in self.model.parameters()) / 1e6,
                 self.device)

    # ---- prompt assembly (recompute strategy) ----
    def build_prompt(self, messages: List[Dict[str, str]]) -> List[int]:
        ids: List[int] = []
        for m in messages:
            role = m.get("role", "user")
            text = m.get("content", "") or ""
            if role == "system":
                ids += self.tok.encode(text) + [self.tok.eos_id]
            else:
                ids += self.tok.encode(text) + [self.tok.eos_id]
        return ids

    # ---- generation ----
    @torch.no_grad()
    def generate(self, prompt_ids: List[int], max_new_tokens: int,
                 temperature: float, stop_strings: List[str],
                 min_new_tokens: int = 1):
        """Yields dict events: {"token_id"}, then {"done": ...}.

        One full forward per token (no KV cache) — first token includes the K-step sea
        recurrence, which is why it is timed separately from prefill.
        """
        eos = self.tok.eos_id
        x = torch.tensor([prompt_ids], device=self.device)
        t_start = time.perf_counter()
        logits = self.model(x)
        prefill_ms = (time.perf_counter() - t_start) * 1000.0
        gen: List[int] = []
        first_token_ms = None
        text_so_far = ""
        finish = "length"
        for step in range(max_new_tokens):
            nxt = self._pick(logits[0, -1], temperature)
            if nxt == eos and len(gen) >= min_new_tokens:
                finish = "stop"
                break
            gen.append(nxt)
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - t_start) * 1000.0
            piece = self.tok.decode([nxt])
            text_so_far += piece
            hit = _match_stop(text_so_far, stop_strings)
            if hit is not None:
                finish = "stop"
                yield {"kind": "token", "id": nxt, "piece": piece,
                       "stop_hit": hit, "prefill_ms": prefill_ms,
                       "first_token_ms": first_token_ms}
                break
            yield {"kind": "token", "id": nxt, "piece": piece,
                   "prefill_ms": prefill_ms, "first_token_ms": first_token_ms}
            x = torch.cat([x, torch.tensor([[nxt]], device=self.device)], dim=1)
            logits = self.model(x)
        yield {"kind": "done", "finish_reason": finish, "n_new": len(gen),
               "prefill_ms": prefill_ms, "first_token_ms": first_token_ms,
               "output_ids": gen}

    def _pick(self, logits_row: torch.Tensor, temperature: float) -> int:
        if temperature <= 0:
            return int(torch.argmax(logits_row).item())
        probs = torch.softmax(logits_row.float() / max(temperature, 1e-5), dim=-1)
        return int(torch.multinomial(probs, 1).item())


def _match_stop(text: str, stops: List[str]) -> Optional[str]:
    """Return the matched stop string if `text` contains any of them."""
    for s in stops:
        if s and s in text:
            return s
    return None


def _greeting_hit(messages: List[Dict[str, str]]) -> Optional[str]:
    """True when the last user turn is a short greeting (template reply, not the model)."""
    last_user = None
    for m in messages:
        if m.get("role") == "user":
            last_user = m
    if not last_user:
        return None
    content = last_user.get("content") or ""
    low = content.lower()
    if any(g in low for g in GREETING_PATTERNS) and len(content) < GREETING_MAX_LEN:
        return content
    return None


def apply_stop(text: str, stops: List[str]) -> str:
    """Cut `text` at the earliest stop occurrence (pure function, unit-tested)."""
    cut = len(text)
    for s in stops:
        if not s:
            continue
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


# ---------------------------------------------------------------- local web UI
WEBUI_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOD V2.0 · 本地测试台</title>
<style>
 :root{--bg:#0f1115;--fg:#e6e6e6;--mut:#9aa4b2;--card:#171a21;--line:#2a2f3a;--acc:#4da3ff;--err:#ff6b6b}
 *{box-sizing:border-box}
 body{margin:0;padding:24px;background:var(--bg);color:var(--fg);
      font:14px/1.55 "Segoe UI",system-ui,"Microsoft YaHei",sans-serif}
 h1{font-size:17px;margin:0 0 4px}
 .sub{color:var(--mut);font-size:12px;margin-bottom:16px}
 .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:14px}
 textarea{width:100%;min-height:78px;background:#0b0d11;color:var(--fg);border:1px solid var(--line);
          border-radius:8px;padding:10px;font:14px/1.5 inherit;resize:vertical}
 .row{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-top:12px}
 label{color:var(--mut);font-size:12px}
 input[type=number]{width:88px;background:#0b0d11;color:var(--fg);border:1px solid var(--line);
                    border-radius:6px;padding:6px 8px}
 button{background:var(--acc);color:#08111f;border:0;border-radius:8px;padding:9px 22px;
        font-weight:600;cursor:pointer}
 button:disabled{opacity:.45;cursor:default}
 #out{white-space:pre-wrap;word-break:break-word;min-height:52px;font-size:15px}
 #out.err{color:var(--err)}
 #timing{color:var(--mut);font-size:12px;margin-top:8px}
 #status{color:var(--mut);font-size:12px}
 pre{white-space:pre-wrap;word-break:break-all;background:#0b0d11;border:1px solid var(--line);
     border-radius:8px;padding:10px;margin:8px 0 0;font-size:12px;max-height:340px;overflow:auto}
 details summary{cursor:pointer;color:var(--mut);font-size:13px}
</style></head><body>
<h1>SOD V2.0 · 本地测试台</h1>
<div class="sub">单轮 · 纯文本 · 仅本机 · tokenizer <b>sod-char-108</b>（字符级，与 tiktoken 不可比）</div>

<div class="card">
  <textarea id="prompt">计算 7 + 8。只输出数字。</textarea>
  <div class="row">
    <span><label for="maxtok">max_tokens</label> <input id="maxtok" type="number" min="1" max="512" value="64"></span>
    <span><label for="temp">temperature</label> <input id="temp" type="number" min="0" max="2" step="0.1" value="0"></span>
    <label><input id="stream" type="checkbox"> 流式</label>
    <button id="send">发送</button>
    <span id="status"></span>
  </div>
</div>

<div class="card">
  <div id="out"></div>
  <div id="timing"></div>
</div>

<div class="card">
  <details><summary>原始响应</summary><pre id="raw"></pre></details>
</div>

<script>
const $ = (id) => document.getElementById(id);
const fmt = (v) => (v === undefined || v === null) ? "-" : v;
function setOut(t, err) { $("out").textContent = t; $("out").classList.toggle("err", !!err); }
function showRaw(t, status, headers) {
  $("raw").textContent = "HTTP " + status + "\\n--- headers ---\\n" + headers + "\\n--- body ---\\n" + t;
}
function hdrTiming(h) { try { return JSON.parse(h) } catch { return null } }

async function send() {
  const body = {
    model: "sod-0.25oc-v2",
    messages: [{ role: "user", content: $("prompt").value }],
    max_tokens: Number($("maxtok").value),
    temperature: Number($("temp").value),
    stream: $("stream").checked
  };
  $("send").disabled = true; $("status").textContent = "";
  $("timing").textContent = ""; setOut("…"); $("raw").textContent = "";
  const t0 = performance.now();
  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
    const headers = [...resp.headers].map(([k, v]) => k + ": " + v).join("\\n");
    $("status").textContent = "HTTP " + resp.status + " · " + (resp.headers.get("x-tokenizer") || "-");
    if (!resp.ok) {
      const t = await resp.text();
      setOut("错误 HTTP " + resp.status + "\\n" + t, true);
      showRaw(t, resp.status, headers);
      return;
    }
    if (body.stream) await readStream(resp, t0, headers);
    else await readPlain(resp, t0, headers);
  } catch (e) {
    setOut("请求失败：" + e, true);
  } finally {
    $("send").disabled = false;
  }
}

async function readPlain(resp, t0, headers) {
  const txt = await resp.text();
  let j = {}; try { j = JSON.parse(txt); } catch {}
  setOut((j.choices && j.choices[0] && j.choices[0].message ? j.choices[0].message.content : "") || "");
  showRaw(txt, resp.status, headers);
  const t = j.x_sod_timing || hdrTiming(resp.headers.get("x_sod_timing"));
  if (t) $("timing").textContent =
    "prefill_ms=" + fmt(t.prefill_ms) + " · first_token_ms=" + fmt(t.first_token_ms) +
    " · 客户端总耗时 " + Math.round(performance.now() - t0) + "ms";
}

async function readStream(resp, t0, headers) {
  const reader = resp.body.getReader(); const dec = new TextDecoder();
  let buf = "", raw = "", text = "", first = null, lastUsage = null, finished = false;
  while (!finished) {
    const { value, done } = await reader.read();
    if (done) break;
    const part = dec.decode(value, { stream: true });
    buf += part; raw += part;
    let i;
    while ((i = buf.indexOf("\\n\\n")) >= 0) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      for (const line of block.split("\\n")) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") { finished = true; break; }
        let j; try { j = JSON.parse(data); } catch { continue; }
        const d = j.choices && j.choices[0] && j.choices[0].delta ? j.choices[0].delta.content : null;
        if (d) { if (first === null) first = performance.now() - t0; text += d; setOut(text); }
        if (j.usage) lastUsage = j.usage;
      }
    }
  }
  showRaw(raw, resp.status, headers);
  const bits = [];
  if (first !== null) bits.push("首 chunk " + Math.round(first) + "ms（客户端实测）");
  bits.push("总 " + Math.round(performance.now() - t0) + "ms");
  if (lastUsage) bits.push("usage " + lastUsage.prompt_tokens + "/" + lastUsage.completion_tokens);
  $("timing").textContent = bits.join(" · ");
}

$("send").addEventListener("click", send);
$("prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) send(); });
</script></body></html>"""



class APIError(Exception):
    def __init__(self, status: int, err_type: str, message: str, param: str = None,
                 code: str = None):
        self.status = status
        self.err_type = err_type
        self.message = message
        self.param = param
        self.code = code
        super().__init__(message)

    def body(self) -> Dict[str, Any]:
        return {"error": {"message": self.message, "type": self.err_type,
                          "param": self.param, "code": self.code}}


# ---------------------------------------------------------------- request schemas
class Message(BaseModel):
    role: str = "user"
    content: Union[str, List[Dict[str, Any]], None] = None


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Message] = Field(default_factory=list)
    temperature: float = 1.0
    top_p: float = 1.0
    n: int = 1
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    seed: Optional[int] = None


class AnthropicRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Message] = Field(default_factory=list)
    system: Optional[Union[str, List[Dict[str, Any]]]] = None
    max_tokens: int = 256
    temperature: float = 1.0
    stream: bool = False
    stop_sequences: Optional[List[str]] = None


# ---------------------------------------------------------------- validation helpers
def _content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict):
                if blk.get("type") == "text":
                    parts.append(blk.get("text", "") or "")
                elif "text" in blk:
                    parts.append(str(blk["text"]))
                elif blk.get("type") == "input_text":
                    parts.append(blk.get("text", "") or "")
        return "".join(parts)
    return str(content)


def validate_chat(req: ChatRequest) -> tuple[List[Dict[str, str]], List[str], int, float]:
    if not req.messages:
        raise APIError(400, "invalid_request_error", "`messages` must not be empty",
                       param="messages", code="empty_messages")
    if req.n != 1:
        raise APIError(400, "invalid_request_error", "only n=1 is supported", param="n",
                       code="unsupported_n")
    if not (0.0 <= req.temperature <= 2.0):
        raise APIError(400, "invalid_request_error",
                       "`temperature` must be between 0 and 2 (got %r)" % req.temperature,
                       param="temperature", code="invalid_temperature")
    mt = req.max_tokens if req.max_tokens is not None else req.max_completion_tokens
    if mt is None:
        mt = DEFAULT_MAX_TOKENS
    if mt < 1:
        raise APIError(400, "invalid_request_error",
                       "`max_tokens` must be >= 1 (got %r)" % mt,
                       param="max_tokens", code="invalid_max_tokens")
    if mt > 512:
        raise APIError(400, "invalid_request_error",
                       "`max_tokens` must be <= 512 (got %r)" % mt,
                       param="max_tokens", code="invalid_max_tokens")
    stops: List[str] = []
    if isinstance(req.stop, str):
        stops = [req.stop]
    elif isinstance(req.stop, list):
        stops = [s for s in req.stop if isinstance(s, str)]
    msgs = []
    for m in req.messages:
        role = (m.role or "user").lower()
        if role not in ("system", "user", "assistant"):
            raise APIError(400, "invalid_request_error",
                           "unsupported role %r" % m.role, param="messages.role",
                           code="invalid_role")
        msgs.append({"role": role, "content": _content_to_text(m.content)})
    return msgs, stops, int(mt), float(req.temperature)


# ---------------------------------------------------------------- app factory
def create_app(ckpt: Optional[str] = None, device: str = "cuda") -> FastAPI:
    engine = SodEngine(ckpt or os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt"), device)
    app = FastAPI(title="SOD V2.0 protocol server", version=SERVER_VERSION)
    app.state.engine = engine

    @app.middleware("http")
    async def add_tokenizer_header(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Tokenizer"] = TOKENIZER_NAME
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        return JSONResponse(exc.body(), status_code=exc.status,
                            headers={"X-Tokenizer": TOKENIZER_NAME})

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        detail = exc.errors()[0] if exc.errors() else {}
        msg = detail.get("msg", "invalid request")
        loc = ".".join(str(x) for x in detail.get("loc", []))
        return JSONResponse(
            {"error": {"message": "%s: %s" % (loc or "body", msg),
                       "type": "invalid_request_error", "param": loc or None,
                       "code": "invalid_request"}},
            status_code=400, headers={"X-Tokenizer": TOKENIZER_NAME})

    # ---- local web UI (single file, no CDN) ----
    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(WEBUI_HTML)

    # ---- models ----
    @app.get("/v1/models")
    async def list_models():
        return {"object": "list",
                "data": [{"id": MODEL_NAME, "object": "model",
                          "created": int(time.time()), "owned_by": "seacot-sod",
                          "metadata": {"tokenizer": TOKENIZER_NAME,
                                       "checkpoint": os.path.basename(engine.ckpt),
                                       "train_step": engine.ckpt_step,
                                       "vocab_size": engine.tok.vocab_size,
                                       "d_model": engine.cfg.d_model,
                                       "d_state": engine.cfg.d_state,
                                       "K": engine.cfg.K,
                                       "slots": engine.cfg.slots}}]}

    @app.get("/v1/models/{model_id}")
    async def get_model(model_id: str):
        if model_id != MODEL_NAME:
            raise APIError(404, "invalid_request_error", "unknown model %r" % model_id,
                           param="model", code="model_not_found")
        return {"id": MODEL_NAME, "object": "model", "owned_by": "seacot-sod"}

    # ---- chat completions ----
    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, request: Request):
        msgs, stops, max_new, temperature = validate_chat(req)
        prompt_ids = engine.build_prompt(msgs)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise APIError(400, "invalid_request_error",
                           "prompt has %d tokens, limit is %d"
                           % (len(prompt_ids), MAX_PROMPT_TOKENS),
                           param="messages", code="context_length_exceeded")

        if req.tools:
            # L6 is a *mock*: we return a syntactically valid tool_call, no semantics.
            return _mock_tool_call(req, engine, prompt_ids)

        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        # ---- template layer: short greetings never reach the model ----
        if _greeting_hit(msgs) is not None:
            n_prompt = len(prompt_ids)
            n_comp = len(engine.tok.encode(GREETING_TEXT))
            log.info("chat.completions template=greeting prompt=%d completion=%d",
                     n_prompt, n_comp)
            if not req.stream:
                return JSONResponse({
                    "id": rid, "object": "chat.completion", "created": created,
                    "model": MODEL_NAME, "system_fingerprint": "sod-0.25oc-template",
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant", "content": GREETING_TEXT},
                                 "finish_reason": "stop", "logprobs": None}],
                    "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_comp,
                              "total_tokens": n_prompt + n_comp},
                    "x_sod_template": "greeting",
                }, headers={"x_sod_template": "greeting"})

            async def greet_stream():
                head = {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_NAME,
                        "choices": [{"index": 0, "delta": {"role": "assistant"},
                                     "finish_reason": None}]}
                yield "data: " + json.dumps(head, ensure_ascii=False) + "\n\n"
                body = {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_NAME,
                        "choices": [{"index": 0,
                                     "delta": {"content": GREETING_TEXT},
                                     "finish_reason": None}]}
                yield "data: " + json.dumps(body, ensure_ascii=False) + "\n\n"
                tail = {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_NAME,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_comp,
                                  "total_tokens": n_prompt + n_comp},
                        "x_sod_template": "greeting"}
                yield "data: " + json.dumps(tail, ensure_ascii=False) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(greet_stream(), media_type="text/event-stream",
                                     headers={"x_sod_template": "greeting"})

        if not req.stream:
            async with engine.lock:
                result = await asyncio.to_thread(
                    _run_generation, engine, prompt_ids, max_new, temperature, stops)
            payload = _chat_payload(rid, created, engine, prompt_ids, result, stops)
            log.info("chat.completions prompt=%d completion=%d prefill_ms=%.1f "
                     "first_token_ms=%s finish=%s", payload["usage"]["prompt_tokens"],
                     payload["usage"]["completion_tokens"], result["prefill_ms"],
                     "%.1f" % result["first_token_time_ms"]
                     if result["first_token_time_ms"] else "None",
                     payload["choices"][0]["finish_reason"])
            return JSONResponse(payload)

        async def event_stream():
            async with engine.lock:
                q: asyncio.Queue = asyncio.Queue()
                loop = asyncio.get_running_loop()

                def worker():
                    try:
                        for ev in engine.generate(prompt_ids, max_new, temperature, stops):
                            loop.call_soon_threadsafe(q.put_nowait, ev)
                    except Exception as exc:                      # pragma: no cover
                        loop.call_soon_threadsafe(q.put_nowait, {"kind": "error",
                                                                 "message": str(exc)})
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, None)

                task = asyncio.create_task(asyncio.to_thread(worker))
                head = {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_NAME,
                        "choices": [{"index": 0, "delta": {"role": "assistant"},
                                     "finish_reason": None}]}
                yield "data: " + json.dumps(head, ensure_ascii=False) + "\n\n"
                text = ""            # everything the model produced so far
                emitted = 0          # how much of apply_stop(text) has been sent
                finish = "length"
                holdback = max([len(s) for s in stops], default=0) - 1  # keep stop chars back
                while True:
                    ev = await q.get()
                    if ev is None:
                        break
                    if ev.get("kind") == "error":
                        yield "data: " + json.dumps(
                            {"error": {"message": ev["message"], "type": "server_error"}},
                            ensure_ascii=False) + "\n\n"
                        break
                    if ev["kind"] == "token":
                        text += ev["piece"]
                        limit = max(0, len(text) - holdback)
                        safe = apply_stop(text[:limit], stops)
                        if len(safe) > emitted:
                            piece = safe[emitted:]
                            emitted = len(safe)
                            chunk = {"id": rid, "object": "chat.completion.chunk",
                                     "created": created, "model": MODEL_NAME,
                                     "choices": [{"index": 0,
                                                  "delta": {"content": piece},
                                                  "finish_reason": None}]}
                            yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                    if ev["kind"] == "done":
                        finish = "stop" if ev["finish_reason"] == "stop" else "length"
                        final_text = apply_stop(text, stops)
                        if len(final_text) > emitted:      # flush the holdback tail
                            piece = final_text[emitted:]
                            emitted = len(final_text)
                            chunk = {"id": rid, "object": "chat.completion.chunk",
                                     "created": created, "model": MODEL_NAME,
                                     "choices": [{"index": 0,
                                                  "delta": {"content": piece},
                                                  "finish_reason": None}]}
                            yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                        completion_tokens = len(engine.tok.encode(final_text))
                        log.info("chat.completions(stream) prompt=%d completion=%d "
                                 "prefill_ms=%.1f first_token_ms=%s finish=%s",
                                 len(prompt_ids), completion_tokens,
                                 ev.get("prefill_ms") or 0.0,
                                 "%.1f" % ev["first_token_ms"]
                                 if ev.get("first_token_ms") else "None", finish)
                        tail = {"id": rid, "object": "chat.completion.chunk",
                                "created": created, "model": MODEL_NAME,
                                "choices": [{"index": 0, "delta": {},
                                             "finish_reason": finish}],
                                "usage": {"prompt_tokens": len(prompt_ids),
                                          "completion_tokens": completion_tokens,
                                          "total_tokens": len(prompt_ids)
                                                          + completion_tokens}}
                        yield "data: " + json.dumps(tail, ensure_ascii=False) + "\n\n"
                await task
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # ---- anthropic messages (phase 2; L3-L7 not covered in V2.0) ----
    @app.post("/v1/messages")
    async def anthropic_messages(req: AnthropicRequest):
        msgs: List[Dict[str, str]] = []
        if req.system:
            msgs.append({"role": "system", "content": _content_to_text(req.system)})
        for m in req.messages:
            msgs.append({"role": (m.role or "user").lower(),
                         "content": _content_to_text(m.content)})
        chat = ChatRequest(messages=[Message(**m) for m in msgs],
                           temperature=req.temperature, max_tokens=req.max_tokens,
                           stream=req.stream,
                           stop=req.stop_sequences)
        _, stops, max_new, temperature = validate_chat(chat)
        prompt_ids = engine.build_prompt(msgs)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise APIError(400, "invalid_request_error",
                           "prompt has %d tokens, limit is %d"
                           % (len(prompt_ids), MAX_PROMPT_TOKENS),
                           param="messages", code="context_length_exceeded")
        mid = "msg_" + uuid.uuid4().hex[:24]
        if req.stream:
            async def anth_stream():
                async with engine.lock:
                    q: asyncio.Queue = asyncio.Queue()
                    loop = asyncio.get_running_loop()

                    def worker():
                        try:
                            for ev in engine.generate(prompt_ids, max_new, temperature,
                                                      stops):
                                loop.call_soon_threadsafe(q.put_nowait, ev)
                        finally:
                            loop.call_soon_threadsafe(q.put_nowait, None)

                    task = asyncio.create_task(asyncio.to_thread(worker))
                    yield ("event: message_start\ndata: " + json.dumps(
                        {"type": "message_start", "message": {
                            "id": mid, "type": "message", "role": "assistant",
                            "content": [], "model": MODEL_NAME, "stop_reason": None,
                            "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0}}},
                        ensure_ascii=False) + "\n\n")
                    yield ("event: content_block_start\ndata: " + json.dumps(
                        {"type": "content_block_start", "index": 0,
                         "content_block": {"type": "text", "text": ""}},
                        ensure_ascii=False) + "\n\n")
                    text = ""
                    while True:
                        ev = await q.get()
                        if ev is None:
                            break
                        if ev["kind"] == "token":
                            text += ev["piece"]
                            yield ("event: content_block_delta\ndata: " + json.dumps(
                                {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": ev["piece"]}},
                                ensure_ascii=False) + "\n\n")
                        elif ev["kind"] == "done":
                            final = apply_stop(text, stops)
                            yield ("event: content_block_stop\ndata: " + json.dumps(
                                {"type": "content_block_stop", "index": 0},
                                ensure_ascii=False) + "\n\n")
                            yield ("event: message_delta\ndata: " + json.dumps(
                                {"type": "message_delta", "delta": {
                                    "stop_reason": "end_turn", "stop_sequence": None},
                                 "usage": {"output_tokens":
                                           len(engine.tok.encode(final))}},
                                ensure_ascii=False) + "\n\n")
                    await task
                yield ("event: message_stop\ndata: " + json.dumps(
                    {"type": "message_stop"}, ensure_ascii=False) + "\n\n")
            return StreamingResponse(anth_stream(), media_type="text/event-stream")

        async with engine.lock:
            result = await asyncio.to_thread(_run_generation, engine, prompt_ids, max_new,
                                             temperature, stops)
        text = apply_stop(result["text"], stops)
        return JSONResponse({
            "id": mid, "type": "message", "role": "assistant", "model": MODEL_NAME,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": len(prompt_ids),
                      "output_tokens": len(engine.tok.encode(text))}})

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "model": MODEL_NAME, "tokenizer": TOKENIZER_NAME,
                "checkpoint": os.path.basename(engine.ckpt)}

    return app


def _run_generation(engine: "SodEngine", prompt_ids: List[int], max_new: int,
                    temperature: float, stops: List[str]) -> Dict[str, Any]:
    """Run the full (serialised) generation and return text + timings."""
    t_req = time.perf_counter()
    pieces: List[str] = []
    done = None
    for ev in engine.generate(prompt_ids, max_new, temperature, stops):
        if ev["kind"] == "token":
            pieces.append(ev["piece"])
        elif ev["kind"] == "done":
            done = ev
    text = "".join(pieces)
    cut = apply_stop(text, stops)
    if cut != text:
        text = cut
    return {"text": text, "finish_reason": done["finish_reason"] if done else "length",
            "n_new": done["n_new"] if done else len(pieces),
            "prefill_ms": done["prefill_ms"] if done else 0.0,
            "first_token_time_ms": done.get("first_token_ms") if done else None,
            "total_ms": (time.perf_counter() - t_req) * 1000.0,
            "output_ids": done["output_ids"] if done else []}


def _chat_payload(rid: str, created: int, engine: "SodEngine", prompt_ids: List[int],
                  result: Dict[str, Any], stops: List[str]) -> Dict[str, Any]:
    text = result["text"]
    completion_tokens = len(engine.tok.encode(text))
    finish = "stop" if result["finish_reason"] == "stop" else "length"
    return {
        "id": rid, "object": "chat.completion", "created": created,
        "model": MODEL_NAME,
        "system_fingerprint": "sod-0.25oc-" + str(engine.ckpt_step),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": finish, "logprobs": None}],
        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": completion_tokens,
                  "total_tokens": len(prompt_ids) + completion_tokens},
        "x_sod_timing": {"prefill_ms": round(result["prefill_ms"], 2),
                         "first_token_ms": round(result["first_token_time_ms"], 2)
                         if result["first_token_time_ms"] is not None else None,
                         "total_ms": round(result["total_ms"], 2)},
    }


def _mock_tool_call(req: ChatRequest, engine: "SodEngine", prompt_ids: List[int]):
    """L6 mock: valid `tool_calls` shape, deliberately no semantics."""
    name = "get_answer"
    if req.tools:
        first = req.tools[0]
        name = (first.get("function") or {}).get("name") or first.get("name") or name
    args = json.dumps({"note": "mock"}, ensure_ascii=False)
    n_prompt = len(prompt_ids)
    return JSONResponse({
        "id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion",
        "created": int(time.time()), "model": MODEL_NAME,
        "choices": [{"index": 0, "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                            "function": {"name": name, "arguments": args}}]},
            "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": n_prompt,
                  "completion_tokens": len(engine.tok.encode(args)),
                  "total_tokens": n_prompt + len(engine.tok.encode(args))},
        "x_sod_mock": "tool_calling_semantics_not_implemented",
    })


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(RUNS, "ckpt_p5d3c10_G4800.pt"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = create_app(args.ckpt, args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
