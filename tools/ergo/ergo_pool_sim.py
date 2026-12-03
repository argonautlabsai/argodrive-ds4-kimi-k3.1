#!/usr/bin/env python3
"""ergo_pool_sim.py ASKS [--gib 148,172,...] [--policy engine|lru|best] [--ms-fixed 37] [--gibs 25]

Replays what a run of ds4-ergo-cuda asked of its expert pool (the file DS4_ERGO_ASKS=FILE wrote: a line for every
list of experts of one layer, "layer expert:uses ...", in the order asked; "# request" lines between requests)
against pools of other sizes, and says how many experts each would have read.

  --gib      pool sizes to try, in GiB of experts (an expert is 34 MiB); default: a range from 54 to 535
  --policy   who gives up a slab when the pool is full:
               engine  the engine's rule: the least sqrt(uses) / (1 + age / 252), age in lists since the last use
               lru     the one used longest ago
               best    the one whose next use is furthest away, known from the file: what no rule can beat
  --ms-fixed, --gibs   for the last column: a token's time that is not reading (ms) and the read rate (GiB/s)

The replay knows one pool (as the engine has with --tp; with the layers split each card holds its own layers'
experts) and no second tier. The engine's own count is in its log; with --policy engine and its pool size the two
should agree closely (not exactly: the engine breaks ties in float32 by slab number).
"""
import sys, math
import numpy as np

EXPERT_GIB = 34.0 * 1048576 / 1073741824

def load(path):
    lists, marks = [], []
    for line in open(path):
        if line.startswith("#"):
            marks.append(len(lists))
            continue
        f = line.split()
        if not f:
            continue
        il = int(f[0])
        ids, uses = [], []
        for t in f[1:]:
            e, u = t.split(":")
            ids.append(il * 256 + int(e))
            uses.append(int(u))
        lists.append((ids, uses))
    return lists, marks

def replay(lists, slabs, policy):
    """returns the number of experts read for each list"""
    n_ids = 64 * 256
    where = np.full(n_ids, -1, dtype=np.int64)          # slab of each expert
    owner = np.full(slabs, -1, dtype=np.int64)
    tick = np.zeros(slabs, dtype=np.int64)
    uses = np.zeros(n_ids, dtype=np.float64)
    used = 0
    reads = np.zeros(len(lists), dtype=np.int64)
    nxt = None
    if policy == "best":
        # for every (list, expert): the index of the next list that asks for it
        last = {}
        nxt = [None] * len(lists)
        for i in range(len(lists) - 1, -1, -1):
            ids = lists[i][0]
            nxt[i] = [last.get(e, 1 << 60) for e in ids]
            for e in ids:
                last[e] = i
        next_of = np.full(n_ids, 1 << 60, dtype=np.int64)
    for i, (ids, u) in enumerate(lists):
        t = i + 1
        for k, e in enumerate(ids):
            uses[e] = u[k]
            if nxt is not None:
                next_of[e] = nxt[i][k]
        miss = []
        for e in ids:
            s = where[e]
            if s >= 0:
                tick[s] = t
            else:
                miss.append(e)
        reads[i] = len(miss)
        for e in miss:
            if used < slabs:
                s = used
                used += 1
            else:
                free = tick != t
                if policy == "engine":
                    age = (t - tick).astype(np.float64)
                    score = np.sqrt(uses[owner]) / (1.0 + age / 252.0)
                elif policy == "lru":
                    score = tick.astype(np.float64)
                else:
                    score = -next_of[owner].astype(np.float64)
                score[~free] = np.inf
                s = int(np.argmin(score))
                if not free[s]:
                    raise SystemExit("a list needs more experts at once than %d slabs" % slabs)
                where[owner[s]] = -1
            owner[s] = e
            where[e] = s
            tick[s] = t
    return reads

def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    path, gibs, policies, ms_fixed, rate = args[0], None, ["engine"], 37.0, 25.0
    i = 1
    while i < len(args):
        if args[i] == "--gib": gibs = [float(x) for x in args[i + 1].split(",")]
        elif args[i] == "--policy": policies = args[i + 1].split(",")
        elif args[i] == "--ms-fixed": ms_fixed = float(args[i + 1])
        elif args[i] == "--gibs": rate = float(args[i + 1])
        else: raise SystemExit("unknown argument " + args[i])
        i += 2
    lists, marks = load(path)
    if gibs is None:
        gibs = [54, 108, 148, 172, 200, 250, 300, 350, 400, 450, 535]
    # a generated token is 63 lists of 8; a prompt's layer-at-a-time lists are longer. Count tokens from the lists of 8.
    gen_lists = np.array([len(ids) == 8 for ids, _ in lists])
    marks = marks + [len(lists)]
    n_req = len(marks) - 1
    half = marks[n_req // 2] if n_req >= 2 else 0
    print("%d lists (%d of a generated token's kind: %.0f tokens), %d requests; the second half of them starts at list %d" %
          (len(lists), gen_lists.sum(), gen_lists.sum() / 63.0, n_req, half))
    print("%-7s %8s %7s | all requests: read a generated token, of those used | second half: read a token, of those used, GiB a token, tok/s at %.0f GiB/s and %.0f ms" %
          ("policy", "pool GiB", "experts", rate, ms_fixed))
    for policy in policies:
        for g in gibs:
            slabs = int(g / EXPERT_GIB)
            reads = replay(lists, slabs, policy)
            def per_token(lo):
                sel = gen_lists.copy()
                sel[:lo] = False
                tokens = sel.sum() / 63.0
                return (reads[sel].sum() / tokens if tokens else 0.0), (reads[sel].sum() / (sel.sum() * 8.0) if sel.sum() else 0.0)
            a, af = per_token(0)
            b, bf = per_token(half)
            gib_token = b * EXPERT_GIB
            print("%-7s %8.0f %7d | %33.1f %14.1f%% | %25.1f %14.1f%% %12.2f %8.1f" %
                  (policy, g, slabs, a, 100 * af, b, 100 * bf, gib_token, 1000.0 / (ms_fixed + 1000.0 * gib_token / rate)))

if __name__ == "__main__":
    main()
