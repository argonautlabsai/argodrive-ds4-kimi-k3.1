#!/usr/bin/env python3
"""The quality table of the 2-bit variants: from the PREFIX.kl files the CUDA engine writes with DS4_ERGO_LOGITS and
DS4_ERGO_LOGITS_REF (one line a position: request, position, token, KL(reference || run), whether the most likely
token is the reference's, the next token's negative log likelihood in the run and in the reference).

  ergo_kl_table.py LABEL=FILE.kl[:GIB] ... [--plain-request N]

For each: positions, mean KL, the share of positions whose most likely token is the reference's, perplexity (the
reference's in brackets), and the same three over the positions whose next token the model would write itself: not
the ones where the chat template puts the next token in (a turn's label System / User / Assistant / CodeExecutor,
<ctrl0> after it, the newline or label after <ctrl100>, <ctrl1> opening an assistant turn). Then the perplexity of the
plain text request (by default the last request of the file). GIB, if given, is the variant's size.
"""
from __future__ import annotations

import math
import sys

LABELS = {4536, 2196, 70701}            # System, User, Assistant (CodeExecutor is two or more pieces: see forced())
CTRL0, CTRL1, CTRL100, NEWLINE = 7, 8, 248, 108


def forced(cur: int, nxt: int, prev: int) -> bool:
    """whether the chat template, not the model, puts token nxt after cur"""
    if nxt in LABELS or nxt == CTRL0:
        return True
    if cur == CTRL100:                  # the newline (or the next conversation's label) after a turn
        return True
    if cur == CTRL0 and prev == 70701 and nxt == CTRL1:
        return True
    return False


def stats(path: str, plain: int | None) -> dict:
    rows = []
    with open(path) as f:
        f.readline()
        for line in f:
            r, p, t, kl, top1, nll, nll_ref = line.split()
            rows.append([int(r), int(p), int(t), float(kl), int(top1), float(nll), float(nll_ref), False])
    for i, row in enumerate(rows):          # the next token is the next row's, in the same request
        if i + 1 < len(rows) and rows[i + 1][0] == row[0] and rows[i + 1][1] == row[1] + 1:
            prev = rows[i - 1][2] if i > 0 and rows[i - 1][0] == row[0] else -1
            row[7] = forced(row[2], rows[i + 1][2], prev)
    last = max(r[0] for r in rows) if plain is None else plain
    out = {"n": len(rows)}
    for name, sel in (("all", lambda r: True), ("gen", lambda r: not r[7])):
        s = [r for r in rows if sel(r)]
        out["kl_" + name] = sum(r[3] for r in s) / len(s)
        out["top1_" + name] = 100.0 * sum(r[4] for r in s) / len(s)
        nl = [r for r in s if not math.isnan(r[5])]
        out["ppl_" + name] = math.exp(sum(r[5] for r in nl) / len(nl))
        out["ref_" + name] = math.exp(sum(r[6] for r in nl) / len(nl))
        out["n_" + name] = len(s)
    nl = [r for r in rows if r[0] == last and not math.isnan(r[5])]
    out["ppl_plain"] = math.exp(sum(r[5] for r in nl) / len(nl)) if nl else float("nan")
    out["ref_plain"] = math.exp(sum(r[6] for r in nl) / len(nl)) if nl else float("nan")
    return out


def main() -> int:
    args, plain = [], None
    a = sys.argv[1:]
    i = 0
    while i < len(a):
        if a[i] == "--plain-request":
            plain = int(a[i + 1])
            i += 2
            continue
        args.append(a[i])
        i += 1
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    print("| variant | GiB | mean KL | top-1 same | perplexity (ref) | written by the model: mean KL | top-1 same | perplexity (ref) | plain text perplexity (ref) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arg in args:
        label, _, rest = arg.partition("=")
        path, _, gib = rest.partition(":")
        s = stats(path, plain)
        print(f"| {label} | {gib or '-'} | {s['kl_all']:.4f} | {s['top1_all']:.2f} % | {s['ppl_all']:.3f} ({s['ref_all']:.3f}) | "
              f"{s['kl_gen']:.4f} | {s['top1_gen']:.2f} % | {s['ppl_gen']:.3f} ({s['ref_gen']:.3f}) | {s['ppl_plain']:.3f} ({s['ref_plain']:.3f}) |")
    print(f"\n{s['n_all']} positions, of them {s['n_gen']} with a next token the model writes itself")
    return 0


if __name__ == "__main__":
    sys.exit(main())
