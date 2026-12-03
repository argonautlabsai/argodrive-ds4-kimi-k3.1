#!/usr/bin/env python3
"""What a drafter could save in READS: the reply's tokens checked in blocks of B, a layer at a time (each expert a
block needs read once), against one token at a time. Every drafted token is taken as accepted (the best case).
Replays routes files (ds4-ergo --routes) with 48 GiB of experts in memory.

  ergo_block_sim.py ROUTES_A PROMPT_TOKENS_A ROUTES_B PROMPT_TOKENS_B
"""
import sys
from collections import OrderedDict, defaultdict

EXPERT_BYTES = 35_651_584
SLOTS = int(48 * 2**30 / EXPERT_BYTES)

def load(path):
    by_pos = defaultdict(dict)
    for line in open(path):
        p = line.split()
        if len(p) >= 3:
            by_pos[int(p[0])][int(p[1])] = [int(x.split(":")[0]) for x in p[2:]]
    return by_pos

def run(by_pos, n_prompt, block):
    cache = OrderedDict()
    def need(keys):
        miss = 0
        for k in keys:
            if k in cache:
                cache.move_to_end(k)
        for k in keys:
            if k in cache:
                continue
            miss += 1
            if len(cache) >= SLOTS:
                cache.popitem(last=False)
            cache[k] = None
        return miss
    positions = sorted(by_pos)
    prompt, gen = [p for p in positions if p < n_prompt], [p for p in positions if p >= n_prompt]
    layers = sorted(by_pos[positions[0]])
    for l in layers:                                   # the prompt a layer at a time, as the engine does
        need(list(dict.fromkeys((l, e) for p in prompt for e in by_pos[p][l])))
    miss = 0
    for i in range(0, len(gen), block):
        group = gen[i:i + block]
        for l in layers:
            miss += need(list(dict.fromkeys((l, e) for p in group for e in by_pos[p][l])))
    return miss / len(gen)

for path, n_prompt in ((sys.argv[1], int(sys.argv[2])), (sys.argv[3], int(sys.argv[4]))):
    by_pos = load(path)
    print(path.rsplit("/", 1)[-1])
    for b in (1, 2, 4, 8):
        m = run(by_pos, n_prompt, b)
        print(f"  blocks of {b}: {m:5.0f} experts = {m * EXPERT_BYTES / 2**30:4.1f} GiB read per generated token")
