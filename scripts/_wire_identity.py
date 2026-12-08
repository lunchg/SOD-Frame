"""_wire_identity.py -- make the proxy say who it is, truthfully.

The identity text was reviewed against the repository and one line overstated the current
state: the growable-expert layer (GPB) exists as code and its growth loop passed 5/5 criteria in
n156, but it is NOT wired into this serving path -- layer 2 is not attached to the live endpoint.
A model that claims a capability it is not currently running is lying, and the standing rule in
this project is that claims are measured. So the text now separates what is built from what is
running, and says plainly which is which.

Also honest about the base: the base is frozen and it IS running here; the growable layer is
implemented and measured but not attached. That distinction is the difference between "I can
grow" and "I have a growable layer that is not currently in the loop".

Injection point: the proxy, prepending a system message and KEEPING the harness's own. Putting
identity in the model's weights would require training, which n193 measured as destroying the
language within 500 steps; putting it in the server's chat template gets overwritten by any
harness that sends its own system prompt.
"""
import io
import sys

PATH = r"D:\SeaCoT\serve_rag.py"

OLD = '''        stream = bool(body.get("stream"))
        if not stream:
            msgs, meta = self.proxy.build_messages(body)'''

NEW = '''        stream = bool(body.get("stream"))
        if not stream:
            # identity first, then retrieval. Both use the same ordering rule: the identity
            # block answers "what are you", the retrieved pages answer "what does the code
            # say", and the harness's own system prompt stays in place so tool use is intact.
            try:
                import identity as _ident
                if body.get("messages"):
                    body["messages"] = _ident.inject(body["messages"])
            except Exception:
                pass
            msgs, meta = self.proxy.build_messages(body)'''

if __name__ == "__main__":
    src = io.open(PATH, encoding="utf-8").read()
    if OLD not in src:
        print("injection point not found")
        sys.exit(1)
    src = src.replace(OLD, NEW, 1)
    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    import ast
    ast.parse(src)
    print("proxy now injects the identity block before retrieval")
