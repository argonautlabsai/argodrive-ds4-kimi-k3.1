#!/usr/bin/env python3
"""A hot list made from one chat, used for another: what a fixed list, and a cache seeded from it, would give
against the cache the engine has now (empty at the start, filled on demand). Replays two routes files
(ds4-ergo --routes) with 48 GiB of experts in memory.

  ergo_hot_sim.py ROUTES_A PROMPT_TOKENS_A ROUTES_B PROMPT_TOKENS_B
"""
import sys
from collections import Counter, OrderedDict

EXPERT_BYTES = 35_651_584
SLOTS = int(48 * 2**30 / EXPERT_BYTES)

def load(path):
    rows = []
    for line in open(path):
        p = line.split()
        if len(p) >= 3:
            rows.append((int(p[0]), int(p[1]), [int(x.split(":")[0]) for x in p[2:]]))
    return rows

def uses(rows, lo=0):
    c = Counter()
    for pos, layer, ex in rows:
        if pos >= lo:
            for e in ex:
                c[(layer, e)] += 1
    return c

def lru(rows, lo, seed=()):
    """Misses on positions >= lo; the cache starts with `seed` (coldest first)."""
    cache = OrderedDict((k, None) for k in seed)
    miss = tot = 0
    for pos, layer, ex in rows:
        for e in ex:
            if (layer, e) in cache:
                cache.move_to_end((layer, e))
        for e in ex:
            k = (layer, e)
            tot += pos >= lo
            if k in cache:
                continue
            miss += pos >= lo
            if len(cache) >= SLOTS:
                cache.popitem(last=False)
            cache[k] = None
    return miss, tot

def report(name, chat, n_prompt, other_name, other, other_prompt):
    gen = len({r[0] for r in chat if r[0] >= n_prompt})
    gib = lambda n: n * EXPERT_BYTES / 2**30
    gu = uses(chat, n_prompt)
    tot = sum(gu.values())
    hot_all = [k for k, _ in uses(other).most_common(SLOTS)]
    hot_gen = [k for k, _ in uses(other, other_prompt).most_common(SLOTS)]
    print(f"== {name}: {gen} generated tokens, hot list from {other_name}")
    m, t = lru(chat, n_prompt)
    print(f"  as now (on demand, LRU):                    {100 * (t - m) / t:4.0f} % in memory, {m / gen:4.0f} experts = {gib(m / gen):4.1f} GiB read a token")
    for label, hot in (("fixed list = other chat's most used", hot_all), ("fixed list = other chat's generated tokens", hot_gen)):
        h = sum(v for k, v in gu.items() if k in set(hot))
        print(f"  {label:<43} {100 * h / tot:4.0f} % in memory, {(tot - h) / gen:4.0f} experts = {gib((tot - h) / gen):4.1f} GiB read a token")
    best = set(k for k, _ in gu.most_common(SLOTS))
    h = sum(v for k, v in gu.items() if k in best)
    print(f"  fixed list, best in hindsight for this chat {100 * h / tot:4.0f} % in memory, {(tot - h) / gen:4.0f} experts = {gib((tot - h) / gen):4.1f} GiB read a token")
    m2, t = lru(chat, n_prompt, seed=list(reversed(hot_all)))
    print(f"  cache seeded with the other's list, then on demand: {m2 / gen:4.0f} experts = {gib(m2 / gen):4.1f} GiB read a token")
    prompt_set = {(l, e) for p, l, ex in chat if p < n_prompt for e in ex}
    print(f"  prompt: {len(prompt_set)} different experts ({gib(len(prompt_set)):.0f} GiB); already in a cache seeded with the list: {len(prompt_set & set(hot_all))} ({100 * len(prompt_set & set(hot_all)) / len(prompt_set):.0f} %)")
    first = [p for p in sorted({r[0] for r in chat}) if p >= n_prompt][:8]
    mf, _ = lru([r for r in chat if r[0] <= first[-1]], n_prompt)
    mf2, _ = lru([r for r in chat if r[0] <= first[-1]], n_prompt, seed=list(reversed(hot_all)))
    print(f"  first 8 generated tokens: {mf / 8:.0f} experts read a token as now, {mf2 / 8:.0f} with the seeded cache")

a, b = load(sys.argv[1]), load(sys.argv[3])
na, nb = int(sys.argv[2]), int(sys.argv[4])
ua, ub = uses(a), uses(b)
print(f"A: {len(ua)} different experts, B: {len(ub)}; in both: {len(set(ua) & set(ub))}; all 16,128 experts weigh 535 GiB")
ta, tb = [k for k, _ in ua.most_common(SLOTS)], [k for k, _ in ub.most_common(SLOTS)]
print(f"the {SLOTS} most used of each (48 GiB): {len(set(ta) & set(tb))} are the same")
per_layer = Counter(l for l, _ in ta)
print(f"A's hot list per layer: least {min(per_layer.values())}, most {max(per_layer.values())}")
report("A (prime-number code)", a, na, "B", b, nb)
report("B (interest rates)", b, nb, "A", a, na)
