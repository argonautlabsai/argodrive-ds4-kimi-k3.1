#!/usr/bin/env python3
"""How many experts a token has to read from disk, for a given amount of memory: replays a routes file.

A routes file (ds4-ergo --routes, ergo_ref --dump) has one line per token and layer: "position layer e:w e:w ...".
The replay keeps the most recently used experts in a cache of the given size and counts, per token, the experts
that were not in it. Sizes are in GiB of expert weights (an expert is 34 MiB).

  ergo_cache_sim.py ROUTES [--prompt N] [--sizes 40,64,150,200]

--prompt N   the first N positions are the prompt; the figures are given for the tokens after it as well
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict

EXPERT_BYTES = 35_651_584
PER_TOKEN = 8 * 63


def replay(routes: list[tuple[int, int, list[int]]], slots: int) -> dict[int, int]:
    """Misses per position with a least-recently-used cache of `slots` experts."""
    cache: OrderedDict[tuple[int, int], None] = OrderedDict()
    misses: dict[int, int] = defaultdict(int)
    for pos, layer, experts in routes:
        for e in experts:                       # the layer's hits are marked before anything is put out
            if (layer, e) in cache:
                cache.move_to_end((layer, e))
        for e in experts:
            key = (layer, e)
            if key in cache:
                continue
            misses[pos] += 1
            if len(cache) >= slots:
                cache.popitem(last=False)
            cache[key] = None
    return misses


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("routes")
    ap.add_argument("--prompt", type=int, default=0)
    ap.add_argument("--sizes", default="40,48,64,100,150,200,300")
    args = ap.parse_args()

    routes: list[tuple[int, int, list[int]]] = []
    with open(args.routes, encoding="ascii") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            routes.append((int(parts[0]), int(parts[1]), [int(x.split(":")[0]) for x in parts[2:]]))
    positions = sorted({r[0] for r in routes})
    if not positions:
        print("no routes")
        return 1
    distinct = {(r[1], e) for r in routes for e in r[2]}
    after = [p for p in positions if p >= args.prompt]
    print(f"{len(positions)} tokens, {len(distinct)} different experts used ({len(distinct) * EXPERT_BYTES / 2**30:.0f} GiB of the model's 535)")
    seen: set[tuple[int, int]] = set()
    new_per_token = []
    for p in positions:
        now = {(r[1], e) for r in routes if r[0] == p for e in r[2]}
        new_per_token.append(len(now - seen))
        seen |= now
    tail = new_per_token[-10:]
    print(f"experts never used before, per token: first {new_per_token[0]}, average of the last {len(tail)} tokens {sum(tail) / len(tail):.0f}")
    print(f"{'memory for experts':>20} {'experts':>8} {'read per token (all)':>22} {'read per token (after the prompt)':>34}")
    for size in [float(x) for x in args.sizes.split(",")]:
        slots = int(size * 2**30 / EXPERT_BYTES)
        misses = replay(routes, slots)
        all_avg = sum(misses[p] for p in positions) / len(positions)
        line = f"{size:>16.0f} GiB {slots:>8} {all_avg:>10.0f} = {all_avg * EXPERT_BYTES / 2**30:>5.1f} GiB"
        if after and args.prompt:
            gen_avg = sum(misses[p] for p in after) / len(after)
            line += f" {gen_avg:>20.0f} = {gen_avg * EXPERT_BYTES / 2**30:>5.1f} GiB"
        print(line)
    print(f"(a token uses {PER_TOKEN} experts = {PER_TOKEN * EXPERT_BYTES / 2**30:.1f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
