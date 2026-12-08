"""_patch_pipeline_order.py -- fix the prefetch order that made the self-test show 0 hits.

The self-test measured cache hits/misses = 0/24 and io_hidden = False. The cause was the
call order in the test loop, not the scheduler:

    pf.begin_layer(layer, last)     # prefetches layer+1 asynchronously
    pf.need(layer, want)            # immediately needs layer... and nothing is there

A pipeline needs the prefetch for layer N+1 to be issued while layer N computes, and the
synchronous need for layer N+1 to happen only after that compute. The loop called both for the
same layer back to back, so the async fetch never had a window to finish in and every page was
a synchronous miss.

This patch reorders the loop to the actual pipeline:

    prefetch(N+1)  ->  compute(N)  ->  need(N+1)  ->  compute(N+1)  -> ...

and adds the metric that matters: how much of the load time landed on the critical path. A page
that arrived during the previous layer's compute is free; a page that was still in flight when
the layer started is exposed.
"""
import io
import sys

PATH = r"D:\SeaCoT\scripts\moe_pipeline.py"


def main():
    src = io.open(PATH, encoding="utf-8").read()

    old = '''    prev_set = None
    t_start = time.perf_counter()
    for step in range(len(routes[0])):
        for layer in range(n_layers):
            last = prev_set
            pf.begin_layer(layer, last)
            want = routes[layer][step]
            tc = time.perf_counter()
            pf.need(layer, want)
            load = time.perf_counter() - tc
            # stand-in for the compute, using the MEASURED per-layer budget
            time.sleep(0.0067)
            compute = time.perf_counter() - tc - load
            metrics.add_layer(compute, load, page * len(want))
            pf.observe(layer, last, want)
            prev_set = want
    total = time.perf_counter() - t_start
    pf.join()'''

    new = '''    prev_set = None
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
            metrics.add_layer(compute, load, page * len(want))
            pf.observe(layer, prev_set, want)
            prev_set = want
    total = time.perf_counter() - t_start
    pf.join()'''

    if old not in src:
        print("PATTERN NOT FOUND")
        return 1
    src = src.replace(old, new, 1)

    # report exposed time separately: that is the design's own health metric
    old2 = '''    print("  cache hits/misses    %d / %d" % (cache.hits, cache.misses))'''
    new2 = '''    print("  cache hits/misses    %d / %d" % (cache.hits, cache.misses))
    print("  exposed (sync wait)  %.3f s of %.2f s total = %.1f%%"
          % (pf.exposed_s, total, 100 * pf.exposed_s / max(total, 1e-9)))
    print("  bytes actually moved %.1f MB (a perfect cache would move far less)"
          % (pf.bytes_moved / 1e6))'''
    if old2 in src:
        src = src.replace(old2, new2, 1)

    io.open(PATH, "w", encoding="utf-8", newline="\n").write(src)
    print("pipeline order patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
