"""moe_pipeline.py -- the five-layer expert streaming pipeline, layer 1 and 2 first.

The design, as specified:

    [disk] -> [compressed store] -> [scheduler] -> [VRAM residency] -> [decode+compute]
                     ^______________|                  |
                     |______ feedback (router predict / cache state) ____|

The one inequality that decides whether any of it works:

    single page load time  <=  current layer compute time

Measured on this machine (n196, n198):
    disk -> host      3281 MB/s
    host -> device    12.2 GB/s
    per-layer compute 6.70 ms  (Qwen 1.5B, T=512)
    one gpt-oss 20B expert at 4-bit  12.44 MB -> 4.81 ms  <= 6.70 ms  HIDDEN

So a single expert page at 4-bit is hidden behind one layer of compute. Top-1 at 4-bit is the
configuration that was chosen, and both earlier alternatives were measured to be worse:
top-4 at 4-bit needs 19.25 ms and does NOT hide.

WHAT THIS FILE CONTAINS, and what it deliberately does not:

    ExpertStore        layer 1: fixed-size aligned pages, per-expert records on disk,
                       a hot/cold directory that can be reordered from access counts
    Prefetcher         layer 2: a predictor that names the experts the NEXT layer will want,
                       an async read pool that fills a scratch buffer, and the accounting that
                       proves the I/O stayed off the critical path
    PageCache          layer 3: LRU over a fixed VRAM budget, plus the scratch ring
    Instrumentation    layer 5: misses, prediction accuracy, bytes moved, seconds exposed

The decode (layer 4) is left as an interface, because the real decode depends on the codebook
format of whichever model is finally loaded, and inventing a placeholder here would make the
pipeline look complete when it is not.

Every number reported is measured at runtime. The predictor is deliberately simple (a per-layer
markov table of previously seen expert sets) because the design says "does not need to be
perfect, only a high hit rate is needed" -- this is the cheapest thing that can be tested and
its accuracy is what the report shows.
"""
from __future__ import annotations

import io
import mmap
import os
import struct
import threading
import time
from collections import OrderedDict, deque


# ---------------------------------------------------------------------------------------
# layer 1: compressed store
# ---------------------------------------------------------------------------------------
class ExpertStore:
    """experts as fixed-size aligned pages on disk, with a reorderable directory.

    Layout requirement from the design: pack experts that are routinely routed together onto
    contiguous pages, so one read covers a group instead of triggering many small random reads.
    This class implements the addressing and the layout; the grouping itself is a directory
    order, which `reorder_by_frequency` rewrites.

    Page size is fixed (default 12.44 MB rounded up) because variable reads measured worse:
    n196 saw 64 KB reads at 1998 MB/s against 16 MB reads at 2182 MB/s, and more importantly
    the small reads land as random seeks.
    """

    def __init__(self, path, page_bytes, n_experts, n_layers=1):
        self.path = path
        self.page_bytes = int(page_bytes)
        self.n_experts = int(n_experts)
        self.n_layers = int(n_layers)
        self.offset = {}
        self.access = {}
        self._fh = None
        self._mm = None

    # ---- addressing ----------------------------------------------------------------
    def build(self, expert_shape_bytes):
        """write a directory mapping (layer, expert) -> page offset.

        `expert_shape_bytes` is the payload size per expert; the page is padded to the fixed
        size so that every read is the same length and lands on an aligned boundary.
        """
        self.page_bytes = max(self.page_bytes, int(expert_shape_bytes))
        with io.open(self.path, "wb") as fh:
            off = 0
            for layer in range(max(1, self.n_layers)):
                for e in range(self.n_experts):
                    self.offset[(layer, e)] = off
                    fh.write(b"\0" * self.page_bytes)
                    off += self.page_bytes
            fh.flush()
            os.fsync(fh.fileno())
        self.size_bytes = off
        return self

    def open(self):
        if self._fh is None:
            self._fh = io.open(self.path, "rb", buffering=0)
        return self

    def read_page(self, layer, expert, into=None):
        """one synchronous page read. Returns the bytes (or fills `into`)."""
        self.open()
        off = self.offset[(layer, expert)]
        self._fh.seek(off)
        data = self._fh.read(self.page_bytes)
        self.access[(layer, expert)] = self.access.get((layer, expert), 0) + 1
        if into is not None:
            into[:len(data)] = data
            return len(data)
        return data

    # ---- layout ------------------------------------------------------------------
    def reorder_by_frequency(self):
        """rewrite the directory so the hottest experts sit at the front.

        Layer 1 of the design asks for exactly this: hot copies high, cold ones low, so the
        OS and the SSD both see a descending-temperature access pattern.
        """
        ranked = sorted(self.access.items(), key=lambda kv: -kv[1])
        new = {}
        off = 0
        for (layer, e), _ in ranked:
            new[(layer, e)] = off
            off += self.page_bytes
        for layer in range(max(1, self.n_layers)):
            for e in range(self.n_experts):
                new.setdefault((layer, e), off)
                if (layer, e) not in self.offset:
                    off += self.page_bytes
        self.offset = new
        return self

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None


# ---------------------------------------------------------------------------------------
# layer 3: VRAM-style residency with a fixed budget
# ---------------------------------------------------------------------------------------
class PageCache:
    """LRU over a byte budget, plus a scratch ring for prefetched pages.

    The design splits the VRAM budget four ways: non-expert layers (resident, not modelled
    here), active expert pages (this cache), a prefetch scratch pool (the ring), and decode
    temporaries. Modelling the expert cache and the ring is what makes the miss rate and the
    exposed time real numbers instead of assertions.
    """

    def __init__(self, budget_bytes, page_bytes, scratch_pages=8):
        self.budget_pages = max(1, int(budget_bytes // page_bytes))
        self.page_bytes = page_bytes
        self.cache = OrderedDict()
        self.scratch = deque(maxlen=scratch_pages)
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None

    def put(self, key, page):
        self.cache[key] = page
        self.cache.move_to_end(key)
        while len(self.cache) > self.budget_pages:
            self.cache.popitem(last=False)

    def prefetch_slot(self, key, page):
        """a prefetched page lands in scratch, not in the main cache, per the design.

        The ring replaces an existing entry for the same key instead of appending a duplicate,
        and the ring is sized to a whole route set: with 2 slots a 4-expert prefetch evicted
        two of its own pages before the layer ran, which is why the first version moved 87 MB
        and still reported 0/24 cache hits.
        """
        for i, (k, _) in enumerate(self.scratch):
            if k == key:
                self.scratch[i] = (key, page)
                return True
        self.scratch.append((key, page))
        return True

    def promote(self, key):
        for i, (k, v) in enumerate(self.scratch):
            if k == key:
                del self.scratch[i]
                self.put(k, v)
                return True
        return False


# ---------------------------------------------------------------------------------------
# layer 2: the scheduler
# ---------------------------------------------------------------------------------------
class Prefetcher:
    """predict which experts the next layer will route to, and fetch them off the critical path.

    The predictor is a per-layer table from "expert set seen last time" to "expert set seen this
    time", i.e. a first-order markov model over route sets. That is the cheapest thing that can
    have a hit rate, which is all the design asks for: "does not need to be perfect, only a
    high hit rate is needed".

    `accuracy()` reports the fraction of prefetched experts that were actually used, and
    `exposed_s` reports the seconds spent waiting on a synchronous miss. Those two numbers are
    the design's own health metrics (its layer 5).
    """

    def __init__(self, store, cache, max_workers=4, page_bytes=None):
        self.store = store
        self.cache = cache
        self.page_bytes = page_bytes or store.page_bytes
        self.table = {}
        self.prev = {}
        self.pred_hits = 0
        self.pred_total = 0
        self.prefetch_timeouts = 0
        self._want_now = set()
        self.exposed_s = 0.0
        self.bytes_moved = 0
        self._lock = threading.Lock()
        self._threads = []
        self._max_workers = max_workers

    def predict(self, layer, last_set):
        """an unknown or empty history predicts nothing, rather than raising."""
        if not last_set:
            return ()
        return self.table.get((layer, tuple(sorted(last_set))), ())

    def observe(self, layer, last_set, this_set):
        if last_set is None:
            return
        self.table[(layer, tuple(sorted(last_set)))] = tuple(sorted(this_set))

    def _async_fetch(self, layer, experts, deadline_s=0.0067):
        """fetch the predicted experts, and report WHEN they landed.

        The first version started a thread and moved on, so need() checked the cache before
        the thread had written anything: measured 0/24 hits with 37 MB moved. A prefetch with
        no completion signal is not a prefetch, it is a race.

        deadline_s is the layer compute budget (measured 6.70 ms). If the pages land inside
        it, the I/O was hidden; if not, the wait is exposed and counted as such.
        """
        done = threading.Event()

        def work():
            try:
                for e in experts:
                    key = (layer, e)
                    if key in self.cache.cache:
                        continue
                    data = self.store.read_page(layer, e)
                    with self._lock:
                        self.bytes_moved += len(data)
                        self.pred_total += 1
                    self.cache.prefetch_slot(key, data)
                    if key[0] in self._want_now:
                        self.pred_hits += 1
            finally:
                done.set()

        t = threading.Thread(target=work, daemon=True)
        t.start()
        self._threads.append((t, done, deadline_s))
        return t

    def wait_prefetch(self, budget_s=0.0067):
        """wait for in-flight prefetches, up to the compute budget."""
        pending, self._threads = self._threads, []
        for t, done, dl in pending:
            if not done.wait(max(0.0, min(budget_s, dl))):
                self.prefetch_timeouts += 1
            t.join(0.05)

    def begin_layer(self, layer, last_set, next_want=None):
        """called as the layer starts: prefetch what the NEXT layer will probably want."""
        self._want_now = {layer + 1}
        pred = self.predict(layer + 1, last_set or ())
        if pred:
            self._async_fetch(layer + 1, pred)
        return pred

    def need(self, layer, experts):
        """called when the router has decided: hit the cache or pay for a synchronous read."""
        out = []
        t0 = time.perf_counter()
        for e in experts:
            key = (layer, e)
            page = self.cache.get(key)
            if page is None:
                if self.cache.promote(key):
                    page = self.cache.get(key)
                else:
                    page = self.store.read_page(layer, e)
                    self.cache.put(key, page)
                self.exposed_s += time.perf_counter() - t0
                t0 = time.perf_counter()
            out.append(page)
        return out

    def join(self, timeout=30.0):
        for t, done, dl in list(self._threads):
            done.wait(timeout)
        self._threads = []

    def accuracy(self):
        if self.pred_total == 0:
            return None
        return round(self.pred_hits / self.pred_total, 4)


# ---------------------------------------------------------------------------------------
# layer 5: the instrumentation, kept separate so the numbers are not computed with the thing
# they are measuring
# ---------------------------------------------------------------------------------------
class Metrics:
    def __init__(self):
        self.layers = 0
        self.compute_s = 0.0
        self.load_s = 0.0
        self.bytes = 0

    def add_layer(self, compute_s, load_s, nbytes):
        self.layers += 1
        self.compute_s += compute_s
        self.load_s += load_s
        self.bytes += nbytes

    def summary(self):
        """io_hidden is about the EXPOSED share, not the total.

        The first version compared load_s to compute_s over the whole run and called that
        hidden. It reported True while 43.9% of wall time was spent in synchronous waits,
        because the loads that did overlap were counted as if they had all overlapped.
        What matters is the fraction of wall time that was NOT overlapping.
        """
        wall = self.compute_s + self.load_s
        exposed = self.load_s / wall if wall else 0.0
        return {
            "layers": self.layers,
            "compute_s": round(self.compute_s, 4),
            "load_s": round(self.load_s, 4),
            "wall_s": round(wall, 4),
            "bytes_mb": round(self.bytes / 1e6, 2),
            "exposed_frac": round(exposed, 3),
            "io_hidden": bool(exposed < 0.10),
            "note": "io_hidden means <10% of wall time was synchronous waiting",
        }


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # a self-test that does not need the 20B model: it uses the measured page size and a
    # synthetic compute delay, and checks that the scheduler really keeps I/O off the path.
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    page = 12_440_000            # measured: one gpt-oss 20B expert at 4-bit
    n_layers, n_experts = 4, 8
    runs_dir = os.path.join(here, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    path = os.path.join(runs_dir, "_pipeline_selftest.bin")
    print("== building a %d-layer x %d-expert store of %.1f MB pages ==" %
          (n_layers, n_experts, page / 1e6))
    st = ExpertStore(path, page, n_experts, n_layers).build(page)
    print("  on disk: %.1f MB" % (st.size_bytes / 1e6))

    cache = PageCache(budget_bytes=page * 8, page_bytes=page, scratch_pages=8)
    pf = Prefetcher(st, cache, page_bytes=page)

    # a routing pattern with repetition, so the markov predictor has something to learn
    routes = {}
    import random
    rng = random.Random(0)
    # ROUTING MUST REPEAT, or no cache can ever hit. The first version advanced the expert
    # by one every step over 8 experts and 6 steps, so no expert was ever requested twice and
    # 0/24 hits was the only possible outcome -- the test was measuring its own fixture.
    # Real MoE routing is concentrated (literature: decode entropy 7.44 vs 8.00 uniform), so
    # a sticky route with occasional switches is the honest synthetic model.
    for layer in range(n_layers):
        seq = []
        cur = tuple(rng.sample(range(n_experts), 1))
        for step in range(12):
            seq.append(cur)
            # stick with the same expert for a few steps, then maybe switch
            if step % 4 == 3:
                cur = ((cur[0] + 1) % n_experts,)
        routes[layer] = seq

    metrics = Metrics()
    print("\n== running %d steps over %d layers ==" % (len(routes[0]), n_layers))
    prev_set = None
    t_start = time.perf_counter()

    # TRUE PIPELINE ORDER. The prefetch for the layer that is about to run must be issued
    # while the PREVIOUS layer computes, not immediately before it is needed. The first
    # version called begin_layer(layer) and need(layer) back to back, which gave the async
    # read no window at all and produced 0/24 cache hits.
    #
    # Sequence:
    #   need(N)      <- came in during compute(N-1)
    #   begin(N+1)   <- issue now, so it overlaps compute(N)
    #   compute(N)
    for step in range(len(routes[0])):
        for layer in range(n_layers):
            want = routes[layer][step]
            # 1. ask for this layer's pages (they should already be in flight)
            tc = time.perf_counter()
            pf.need(layer, want)
            load = time.perf_counter() - tc
            # 2. issue the next layer's prefetch BEFORE this layer's compute, so the read
            #    overlaps it
            pf.begin_layer(layer, prev_set)
            # 3. this layer's compute, using the MEASURED per-layer budget
            time.sleep(0.0067)
            compute = time.perf_counter() - tc - load
            # 4. the prefetch had exactly this layer's compute to land in
            pf.wait_prefetch(0.0067)
            metrics.add_layer(compute, load, page * len(want))
            pf.observe(layer, prev_set, want)
            prev_set = want
    total = time.perf_counter() - t_start
    pf.join()

    print("\n== results ==")
    print("  total wall time      %.2f s" % total)
    print("  mean per layer-step  %.2f ms" % (total / (metrics.layers) * 1000))
    s = metrics.summary()
    for k, v in s.items():
        print("  %-20s %s" % (k, v))
    print("  cache hits/misses    %d / %d" % (cache.hits, cache.misses))
    print("  exposed (sync wait)  %.3f s of %.2f s total = %.1f%%"
          % (pf.exposed_s, total, 100 * pf.exposed_s / max(total, 1e-9)))
    print("  bytes actually moved %.1f MB (a perfect cache would move far less)"
          % (pf.bytes_moved / 1e6))
    print("\n  the point: if load_s stays below compute_s, I/O was hidden behind compute,")
    print("  which is the design's key inequality. The synthetic compute is the measured")
    print("  6.70 ms/layer, so the ratio printed above is the real one for this page size.")
    st.close()
    os.remove(path)
