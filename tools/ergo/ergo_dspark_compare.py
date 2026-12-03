#!/usr/bin/env python3
"""ergo_dspark_compare.py: two drafters' drafts of the same export, side by side.

  python3 tools/ergo/ergo_dspark_compare.py MINE.json REFERENCE.json

Both files hold, for every anchor position, the 8 drafted tokens, the confidence head's figures and how many drafts
the big model accepted: ergo-dspark-test --json writes one, the reference's accept.py --json the other. Two correct
implementations do not draft the same tokens everywhere (bfloat16 results are rounded again at every step; the
reference documents 3 to 11 % of drafted tokens differing); what must agree is the acceptance.
"""
from __future__ import annotations

import json
import sys

BLOCK = 8


def load(path: str) -> dict[int, dict]:
    with open(path) as f:
        data = json.load(f)
    return {int(a["position"]): a for a in data["anchors"]}


def summary(name: str, anchors: dict[int, dict]) -> None:
    full = [a for a in anchors.values() if a["available"] == BLOCK]
    hist = [0] * (BLOCK + 1)
    for a in full:
        hist[a["accepted"]] += 1
    first, last = min(anchors), max(anchors)
    p, passes = first, 0
    while p <= last:                                    # as a decoder goes: the kept drafts and the big model's own token
        passes += 1
        p += anchors[p]["accepted"] + 1
    tokens = min(p, last + 1) - first
    mean = sum(a["accepted"] for a in full) / len(full) if full else 0.0
    print(f"{name}: {len(anchors)} anchors, {len(full)} with 8 known next tokens: {mean:.3f} accepted of 8 on average; "
          f"chained {tokens} tokens in {passes} passes = {tokens / passes:.3f} a pass")
    print("   accepted   " + " ".join(f"{i:5d}" for i in range(BLOCK + 1)))
    print("   positions  " + " ".join(f"{v:5d}" for v in hist))


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    mine, ref = load(sys.argv[1]), load(sys.argv[2])
    common = sorted(set(mine) & set(ref))
    if not common:
        print("the two files have no anchor position in common")
        return 1
    summary("this engine", {p: mine[p] for p in common})
    summary("reference  ", {p: ref[p] for p in common})
    tokens = blocks = accepted_differs = in_tail = 0
    conf_gap = 0.0
    by_index = [0] * BLOCK
    for p in common:
        a, b = mine[p], ref[p]
        differ = [j for j in range(BLOCK) if a["draft"][j] != b["draft"][j]]
        tokens += len(differ)
        for j in differ:
            by_index[j] += 1
        if differ:
            blocks += 1
            # the first difference is past what the big model accepted of either draft: nothing was lost or won
            if differ[0] >= max(a["accepted"], b["accepted"]):
                in_tail += 1
        if a["accepted"] != b["accepted"]:
            accepted_differs += 1
        conf_gap += sum(abs(x - y) for x, y in zip(a["confidence"], b["confidence"])) / BLOCK
    n = len(common)
    print(f"drafted tokens that differ: {tokens} of {n * BLOCK} ({100.0 * tokens / (n * BLOCK):.1f} %), in {blocks} of {n} blocks; "
          f"in {in_tail} of those the first difference is after the last accepted draft")
    print("   by draft   " + " ".join(f"{j + 1:5d}" for j in range(BLOCK)))
    print("   differ     " + " ".join(f"{v:5d}" for v in by_index))
    print(f"blocks with a different accepted count: {accepted_differs} of {n}")
    print(f"confidence: mean difference {conf_gap / n:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
