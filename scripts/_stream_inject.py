"""_stream_inject.py -- apply identity and retrieval to STREAMING requests too.

The bug this fixes, reported by the owner from the live harness:

    "I'm powered by the DeepSeek OSS 20B model (the gpt-oss-20b-MXFP4.gguf model)"

and the context stayed at 1% where a normal model would be at 5%. Both at once, which pointed at
one cause: the streaming path skipped the rewrite.

    stream = bool(body.get("stream"))
    if not stream:            <-- identity injected here
        ...inject...
    # streaming forwarded untouched

DeepSeek Harness streams, so every request took the untouched path. The model then answered from
what it could infer on its own, and like any model reading a filename it guessed at the brand --
"gpt-oss" became "DeepSeek OSS".

The earlier comment claimed "rewriting a stream means re-encoding it, which risks corrupting the
SSE framing". That is wrong: the rewrite happens to the REQUEST body before it is sent. The
upstream server produces the SSE; nothing on the response side changes. So the fix is to run the
same two rewrites regardless of stream, and keep the response relayed byte-for-byte.

Cost note, since it is paid on the streaming path: the identity block is ~505 tokens, about 1.5 s
of prefill at the measured 330 prompt tok/s, and only on a new conversation prefix.
"""
import io
import sys

PATH = r"D:\SeaCoT\serve_rag.py"

# The whole do_POST body handling is replaced, because the branch structure is the bug.
OLD_MARKER = "        stream = bool(body.get(\"stream\"))"

NEW = '''        stream = bool(body.get("stream"))

        # Identity and retrieval apply to BOTH paths. The first version wrapped them in
        # "if not stream", so every request from a streaming harness -- which is most of them --
        # bypassed both. The model then described itself from the filename alone and answered
        # "DeepSeek OSS 20B", and retrieval never inserted a page, which is why the context
        # stayed at 1% while a normally-behaving client would show more.
        #
        # The rewrite is on the REQUEST, before forwarding. The SSE response is still relayed
        # byte-for-byte, so framing cannot be affected.
        try:
            import identity as _ident
            if body.get("messages"):
                body["messages"] = _ident.inject(body["messages"])
        except Exception:
            pass

        msgs, meta = self.proxy.build_messages(body)
        if meta:
            body["messages"] = msgs
            with self.proxy.lock:
                self.proxy.stats["retrieved"] += 1
        else:
            with self.proxy.lock:
                self.proxy.stats["passthrough"] += 1
        with self.proxy.lock:
            self.proxy.stats["requests"] += 1

        if stream:
            try:
                r = self.proxy.forward(self.path, body, self.headers)
                self.send_response(r.status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                if meta:
                    # a streaming client cannot read a header reliably after the stream starts,
                    # so these are informational only
                    self.send_header("X-Retrieved-Pages", str(len(meta["pages"])))
                self.end_headers()
                while True:
                    chunk = r.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except Exception:
                pass
            return

        try:
            r = self.proxy.forward(self.path, body, self.headers)
            data = r.read()
            self.send_response(r.status)
            ct = r.headers.get("Content-Type", "application/json")
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            if meta:
                self.send_header("X-Retrieved-Pages", str(len(meta["pages"])))
                self.send_header("X-Retrieved-Chars", str(meta["ctx_chars"]))
            self.end_headers()
            self.wfile.write(data)
        except urllib.error.HTTPError as e:
            self._json(e.code, {"error": e.read().decode("utf-8", "replace")[:400]})
        except Exception as e:
            self._json(502, {"error": "%s: %s" % (type(e).__name__, str(e)[:200])})
        return
'''

TAIL_START = "        # streaming is forwarded without retrieval: rewriting a stream means re-encoding it,"


def main():
    src = io.open(PATH, encoding="utf-8").read()
    a = src.index(OLD_MARKER)
    b = src.index(TAIL_START)
    # b points at the old streaming block; find its end (the next method definition)
    end = src.index("    def do_GET(self)", b) if "    def do_GET(self)" in src[b:] else -1
    # do_GET comes before do_POST, so instead cut to the end of the old else-block: the line
    # that closes it is the last "        return" before the next top-level def
    nxt = src.find("\ndef main(", b)
    if nxt < 0:
        print("could not find the end of the old streaming block")
        return 1
    src = src[:a] + NEW + "\n\n" + src[nxt:]
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    import ast
    ast.parse(src)
    print("streaming path now gets identity + retrieval")
    return 0


if __name__ == "__main__":
    sys.exit(main())
