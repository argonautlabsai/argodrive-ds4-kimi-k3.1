#!/usr/bin/env python3
"""Expert placement for Qwen 4 full tensor parallelism (DS4_QWEN4_FULL_TP=1).

Reads expert counts written by a run with DS4_QWEN4_FTP_ROUTE_COUNTS=counts.txt ("rows R", then one line a layer:
"layer count_0 ... count_255") and writes a placement for DS4_QWEN4_FTP_PLACEMENT=placement.txt: for each layer the
expert ids in a new order, the first half of which the first card owns. Each layer's experts are split into two equal
halves whose costs are as close as possible, so that neither card waits for the other after the experts.

A card's cost for an expert is the rows routed to it plus a fixed part (the weights it reads and its tiles whatever the
row count), --fixed rows by default. The output does not depend on the placement: only which card computes an expert.

    python3 ftp_placement.py counts.txt placement.txt [--fixed 32]
"""
import argparse
import sys


def split(costs):
    """Two halves of equal size, costs as even as possible: largest first to the cheaper half, then improving swaps."""
    n = len(costs)
    half = (n + 1) // 2
    order = sorted(range(n), key=lambda e: -costs[e])
    sides = [[], []]
    tot = [0.0, 0.0]
    for e in order:
        s = 0 if tot[0] <= tot[1] else 1
        if len(sides[s]) >= (half if s == 0 else n - half):
            s = 1 - s
        sides[s].append(e)
        tot[s] += costs[e]
    improved = True
    while improved:
        improved = False
        diff = tot[0] - tot[1]
        best = (abs(diff), None, None)
        for i, a in enumerate(sides[0]):
            for j, b in enumerate(sides[1]):
                d = abs(diff - 2 * (costs[a] - costs[b]))
                if d < best[0] - 1e-9:
                    best = (d, i, j)
        if best[1] is not None:
            i, j = best[1], best[2]
            a, b = sides[0][i], sides[1][j]
            sides[0][i], sides[1][j] = b, a
            tot[0] += costs[b] - costs[a]
            tot[1] += costs[a] - costs[b]
            improved = True
    return sorted(sides[0]), sorted(sides[1]), tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("counts")
    ap.add_argument("placement")
    ap.add_argument("--fixed", type=float, default=32.0, help="the fixed cost of an expert, in rows (default 32)")
    args = ap.parse_args()
    layers = []
    for line in open(args.counts):
        f = line.split()
        if not f or f[0] == "rows":
            continue
        layers.append((int(f[0]), [int(x) for x in f[1:]]))
    with open(args.placement, "w") as out:
        before = after = 0.0
        for il, counts in layers:
            if not any(counts):
                continue
            costs = [c + args.fixed for c in counts]
            n = len(costs)
            h = (n + 1) // 2
            b0, b1 = sum(costs[:h]), sum(costs[h:])
            a, b, tot = split(costs)
            before += abs(b0 - b1) / 2
            after += abs(tot[0] - tot[1]) / 2
            out.write(f"{il} " + " ".join(str(e) for e in a + b) + "\n")
        print(f"{len(layers)} layers: the slower card's excess cost summed over layers {before:.0f} -> {after:.0f} rows",
              file=sys.stderr)


if __name__ == "__main__":
    main()
