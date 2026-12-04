#!/usr/bin/env python3
"""What an importance file (DS4_ERGO_IMATRIX of the CUDA engine; ds4_ergo_q2.h) says about routing: how many of the
16,128 routed experts calibration reached, and how the tokens are spread over them.

  ergo_imx_stats.py FILE.imx [--top 0.1,0.2,0.3]

Prints the positions and requests, the experts reached (in all and per layer, least and most), the share of all
expert uses that the most-used fraction of experts takes (over the whole model, as ergo_2bit_pack.py --keep ranks
them), and the spread of one layer's counts (min, median, max of tokens an expert).
"""
from __future__ import annotations

import struct
import sys

HEADER, UP, DOWN, LAYERS, EXPERTS = 4096, 8192, 4096, 64, 256
RECORD = 32 + 4 * (UP + 2 * DOWN)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    tops = [0.1, 0.2, 0.3]
    if "--top" in sys.argv:
        tops = [float(x) for x in sys.argv[sys.argv.index("--top") + 1].split(",")]
    counts = {}
    with open(sys.argv[1], "rb") as f:
        head = f.read(HEADER)
        if head[:8] != b"ERGOIMX1":
            raise SystemExit("not an importance file")
        positions, requests = struct.unpack("<QQ", head[32:48])
        for il in range(1, LAYERS):
            for e in range(EXPERTS):
                f.seek(HEADER + ((il - 1) * EXPERTS + e) * RECORD)
                counts[(il, e)] = struct.unpack("<Qd", f.read(16))
    total = sum(c for c, _ in counts.values())
    reached = sum(1 for c, _ in counts.values() if c)
    per_layer = [sum(1 for e in range(EXPERTS) if counts[(il, e)][0]) for il in range(1, LAYERS)]
    print(f"{positions} positions of {requests} requests; {total} expert uses ({total / max(positions, 1):.2f} a position, "
          f"{total / max(positions, 1) / (LAYERS - 1):.2f} a position and layer)")
    print(f"experts reached: {reached} of {(LAYERS - 1) * EXPERTS}; per layer {min(per_layer)} to {max(per_layer)} of {EXPERTS}; "
          f"never reached: {(LAYERS - 1) * EXPERTS - reached}")
    ranked = sorted((c for c, _ in counts.values()), reverse=True)
    for t in tops:
        n = int(round(t * len(ranked)))
        print(f"the most used {100 * t:.0f} % of experts ({n}) take {100 * sum(ranked[:n]) / max(total, 1):.1f} % of the uses")
    for il in (1, 2, 16, 32, 48, 62, 63):
        c = sorted(counts[(il, e)][0] for e in range(EXPERTS))
        print(f"layer {il:2d}: tokens an expert min {c[0]}, quartiles {c[64]} / {c[128]} / {c[192]}, max {c[-1]}; "
              f"its top 10 % take {100 * sum(c[-26:]) / max(sum(c), 1):.1f} % of its uses")
    return 0


if __name__ == "__main__":
    sys.exit(main())
