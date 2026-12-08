"""_strip_rag.py -- put the proxy back to plain pass-through, and make the two rewrites opt-in.

The owner's report:

    你好，你是什么模型?  ->  answered with a timestamp and an explanation of why it could not
                             compute an elapsed time

That is not a model failure. The request carried the identity block plus three retrieved pages
about timestamps, and the actual question -- a greeting plus "what model are you" -- was
buried underneath them. Each piece I added was defensible in isolation and the combination was
not: retrieval fired on a greeting, and the reference block was large enough to become the
subject.

So the default goes back to what the owner had working:

    proxy starts in PASS-THROUGH mode. identity off, retrieval off.
    both become flags: --identity, --retrieve

That way "just forward my requests" is the behaviour unless asked otherwise, and any experiment
is one flag away from being undone. Nothing is deleted -- the index, the identity text and the
retrieval code all stay -- they simply stop being on the path by default.

The turn count also drops: with both off, a greeting costs the same as talking to the model
directly.
"""
import argparse
import io
import sys

PATH = r"D:\SeaCoT\serve_rag.py"


def main():
    src = io.open(PATH, encoding="utf-8").read()
    changed = []

    # ---- 1. flags, defaulting to off ---------------------------------------------
    a = 'ap.add_argument("--min-score", type=float, default=11.0)'
    b = ('ap.add_argument("--min-score", type=float, default=11.0)\n'
         '    ap.add_argument("--identity", action="store_true",\n'
         '                    help="prepend the SOD V3.0 identity block (default: off)")\n'
         '    ap.add_argument("--retrieve", action="store_true",\n'
         '                    help="inject retrieved pages (default: off)")')
    if a in src:
        src = src.replace(a, b, 1)
        changed.append("--identity / --retrieve flags added, both default OFF")

    # ---- 2. Proxy gains the two switches ----------------------------------------
    a = "    def __init__(self, upstream, corpus, top_k=3, min_score=11.0, max_ctx_chars=9000):"
    b = ("    def __init__(self, upstream, corpus, top_k=3, min_score=11.0, max_ctx_chars=9000,\n"
         "                 identity=False, retrieve=False):")
    if a in src:
        src = src.replace(a, b, 1)
        a2 = "        self.proxy_lock = None" if "self.proxy_lock = None" in src else None
        # insert the switches right after the upstream assignment
        a3 = '        self.upstream = upstream.rstrip("/")'
        b3 = ('        self.upstream = upstream.rstrip("/")\n'
              '        self.identity_on = identity\n'
              '        self.retrieve_on = retrieve')
        if a3 in src:
            src = src.replace(a3, b3, 1)
            changed.append("Proxy stores identity_on / retrieve_on")

    # ---- 3. gate the identity injection -----------------------------------------
    a = '''        try:
            import identity as _ident
            if body.get("messages"):
                body["messages"] = _ident.inject(body["messages"])
        except Exception:
            pass

        msgs, meta = self.proxy.build_messages(body)'''
    b = '''        if self.proxy.identity_on:
            try:
                import identity as _ident
                if body.get("messages"):
                    body["messages"] = _ident.inject(body["messages"])
            except Exception:
                pass

        if self.proxy.retrieve_on:
            msgs, meta = self.proxy.build_messages(body)
        else:
            msgs, meta = body.get("messages"), None'''
    if a in src:
        src = src.replace(a, b, 1)
        changed.append("identity and retrieval gated behind the flags")

    # ---- 4. pass the flags through from main() ----------------------------------
    a = "    Handler.proxy = Proxy(a.upstream, corpus, top_k=a.top_k, min_score=a.min_score)"
    b = ("    Handler.proxy = Proxy(a.upstream, corpus, top_k=a.top_k, min_score=a.min_score,\n"
         "                         identity=a.identity, retrieve=a.retrieve)")
    if a in src:
        src = src.replace(a, b, 1)
        changed.append("main() passes the flags")

    # ---- 5. say what mode it is in ----------------------------------------------
    a = '    say("  ready: http://%s:%d/v1" % (a.host, a.port))'
    b = ('    say("  mode: identity=%s retrieve=%s"\n'
         '        % ("on" if a.identity else "OFF", "on" if a.retrieve else "OFF"))\n'
         '    say("  ready: http://%s:%d/v1" % (a.host, a.port))')
    if a in src:
        src = src.replace(a, b, 1)
        changed.append("startup banner reports the mode")

    if len(changed) < 3:
        print("only %d changes applied; aborting rather than half-patching" % len(changed))
        for c in changed:
            print("  " + c)
        return 1

    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    import ast
    ast.parse(src)
    print("patched:")
    for c in changed:
        print("  " + c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
