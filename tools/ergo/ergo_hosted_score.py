#!/usr/bin/env python3
"""Upstream's hosted-continuation benchmark for Ergo (antirez/ds4, branch ergo,
gguf-tools/quality-testing/data/ergo-1.0-morph-fp4-20261202), scored with this repository's CUDA engine. Standard
library only; nothing of upstream's is run: its manifest, prefixes, continuations and log-probability slices are read
as data, and the definitions below follow its scorer (gguf-tools/quality-testing/score_official.c).

  ergo_hosted_score.py requests FIXTURE MODEL_DIR OUT_DIR
      OUT_DIR/requests: a line "gen 1 ids ..." for each manifest row, the prefix's ids (the rendered chat text as it
      is) and then the target's (the continuation as plain text), for ds4-ergo-cuda --serve with
      DS4_ERGO_LOGITS=PREFIX DS4_ERGO_LOGITS_LAST=26; OUT_DIR/rows.tsv: each row's prompt and target token counts.
  ergo_hosted_score.py score FIXTURE MODEL_DIR OUT_DIR PREFIX.nll [LABEL]
      The pooled table, upstream's format.
  ergo_hosted_score.py paired FIXTURE MODEL_DIR OUT_DIR PREFIX.nll [LABEL]
      Against upstream's own GGUF, case by case: its per-row results (FIXTURE/results/{metal,cuda,rocm}.tsv, each
      row once, Metal for the rows every backend scored, as its summary pools them) and ours, and a bootstrap over
      the 112 cases (10,000 resamples) of the difference in pooled negative log likelihood a token (ours less
      upstream's; negative: ours fits the hosted text better), openings and answers, and in same-first-choice.

Definitions (score_official.c): every target token is scored after the exact preceding reference tokens: its
negative log likelihood -(logit - log sum exp(logits)) under the full softmax, and the most likely token (the
lowest id among equal maxima). Opening rows (case_N-reasoning) and answer rows (case_N-answer) are pooled
separately, token-weighted: perplexity exp(sum nll / tokens). An answer row's hosted log probabilities count when
the hosted slice has as many positions as the target and every position's bytes are the target token's bytes.
Hosted perplexity: exp of the mean of minus the hosted log probability of the sampled token. Same first choice:
among the hosted top alternatives with exactly the largest log probability, the one whose bytes are exactly one
token (preferring our most likely token among ties) is compared with our most likely token; a position counts when
one maps. Extra nats: the mean, over aligned answer tokens, of our negative log likelihood less the hosted one.
Short: cases below 100; long: 100 and above.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ergo_tok import ErgoTokenizer  # noqa: E402

SUITE = "ergo-1.0-morph-fp4-20261202"


def rows_of(fixture: Path) -> list[tuple[str, Path, Path, Path | None]]:
    out = []
    for line in open(fixture / "manifest.tsv", encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        rel = [Path(x.split(SUITE + "/", 1)[1]) if x else None for x in f[1:]]
        out.append((f[0], fixture / rel[0], fixture / rel[1], fixture / rel[2] if len(rel) > 2 and rel[2] else None))
    return out


def token_bytes(tok: ErgoTokenizer, i: int) -> bytes:
    if i in tok.byte_of:
        return bytes([tok.byte_of[i]])
    return tok.pieces[i].replace("▁", " ").encode("utf-8")


def alt_token(tok: ErgoTokenizer, b: bytes) -> int:
    """score_official.c api_alt_token_id: the bytes as exactly one token with exactly these bytes, else -1"""
    if not b or 0 in b or b"\xef\xbf\xbd" in b:
        return -1
    try:
        ids = tok.encode(b.decode("utf-8"))
    except UnicodeDecodeError:
        ids = [tok.byte_ids[b[0]]] if len(b) == 1 else []
    return ids[0] if len(ids) == 1 and token_bytes(tok, ids[0]) == b else -1


def cmd_requests(fixture: Path, model: Path, out: Path) -> None:
    tok = ErgoTokenizer(model)
    out.mkdir(parents=True, exist_ok=True)
    prev: list[int] = []
    with open(out / "requests", "w") as rq, open(out / "rows.tsv", "w") as rt:
        rt.write("row\tprompt_tokens\ttarget_tokens\tkept\n")
        for name, pf, cf, _ in rows_of(fixture):
            p = tok.encode(pf.read_text(encoding="utf-8"))
            t = tok.encode(cf.read_text(encoding="utf-8"))
            ids = p + t
            kept = 0                        # what the engine's --serve takes over from the request before
            while kept < len(prev) and kept < len(ids) - 1 and prev[kept] == ids[kept]:
                kept += 1
            if kept > len(p) - 1:
                raise SystemExit(f"{name}: a scored position would be taken over from the request before")
            rq.write("gen 1 ids " + ",".join(map(str, ids)) + "\n")
            rt.write(f"{name}\t{len(p)}\t{len(t)}\t{kept}\n")
            prev = ids


def per_row(fixture: Path, model: Path, out: Path, nll_path: Path) -> dict[str, dict]:
    """each row's sums: nll, tokens and, for an aligned answer row, top-1 match and count"""
    tok = ErgoTokenizer(model)
    rows = rows_of(fixture)
    meta = [l.rstrip("\n").split("\t") for l in list(open(out / "rows.tsv"))[1:]]
    by_req: dict[int, dict[int, tuple[int, float, int]]] = {}
    for line in list(open(nll_path))[1:]:
        r, pos, cur, nxt, nll, best = line.split()
        by_req.setdefault(int(r), {})[int(pos)] = (int(nxt), float(nll), int(best))
    res = {}
    for ri, ((name, pf, cf, lf), (_, plen, tlen, _)) in enumerate(zip(rows, meta)):
        plen, tlen = int(plen), int(tlen)
        target = tok.encode(cf.read_text(encoding="utf-8"))
        loc = [by_req[ri][plen - 1 + i] for i in range(tlen)]
        assert all(loc[i][0] == target[i] for i in range(tlen)), name
        d = {"nll": sum(x[1] for x in loc), "tokens": tlen, "top1_match": 0, "top1_count": 0}
        if name.endswith("answer") and lf is not None:
            pos = json.loads(lf.read_text(encoding="utf-8"))["choices"][0]["logprobs"]["content"]
            if len(pos) == tlen and all(bytes(p["bytes"]) == token_bytes(tok, target[i]) for i, p in enumerate(pos)):
                for i, p in enumerate(pos):
                    alts = p.get("top_logprobs") or []
                    top = max((a["logprob"] for a in alts), default=-math.inf)
                    ref = -1
                    for a in alts:
                        if a["logprob"] != top:
                            continue
                        t = alt_token(tok, bytes(a["bytes"]))
                        if t >= 0 and (ref < 0 or t == loc[i][2]):
                            ref = t
                    if ref >= 0:
                        d["top1_count"] += 1
                        d["top1_match"] += 1 if ref == loc[i][2] else 0
        res[name] = d
    return res


def upstream_rows(fixture: Path) -> dict[str, dict]:
    import csv
    shared = set(json.loads((fixture / "results/summary.json").read_text())["shared_ids"])
    got: dict[str, dict[str, dict]] = {}
    for b in ("metal", "cuda", "rocm"):
        for r in csv.DictReader(open(fixture / f"results/{b}.tsv"), delimiter="\t"):
            got.setdefault(r["id"], {})[b] = r
    out = {}
    for i, d in got.items():
        r = d["metal"] if i in shared else next(iter(d.values()))
        out[i] = {"nll": float(r["nll"]), "tokens": int(r["target_tokens"]), "top1_match": int(r["api_top1_match"]),
                  "top1_count": int(r["api_top1_count"])}
    return out


def cmd_paired(fixture: Path, model: Path, out: Path, nll_path: Path, label: str) -> None:
    import random
    ours, up = per_row(fixture, model, out, nll_path), upstream_rows(fixture)
    cases = sorted({n[:8] for n in ours})
    rng = random.Random(1)
    print(f"{label} against upstream's GGUF, ours less upstream's, 95 % interval over the 112 cases:")
    for kind in ("reasoning", "answer"):
        def delta(sample: list[str]) -> tuple[float, float]:
            a = [n for c in sample for n in (c + "-" + kind,) if n in ours]
            tokens = sum(ours[n]["tokens"] for n in a)
            d_nll = (sum(ours[n]["nll"] for n in a) - sum(up[n]["nll"] for n in a)) / tokens
            cnt = sum(ours[n]["top1_count"] for n in a)
            d_top = (sum(ours[n]["top1_match"] for n in a) - sum(up[n]["top1_match"] for n in a)) / cnt if cnt else 0.0
            return d_nll, d_top
        point = delta(cases)
        boots = sorted(delta([rng.choice(cases) for _ in cases]) for _ in range(10000))
        lo_n, hi_n = sorted(b[0] for b in boots)[250], sorted(b[0] for b in boots)[9749]
        name = "opening" if kind == "reasoning" else "answer"
        line = f"  {name}: {point[0]:+.4f} nats a token [{lo_n:+.4f}, {hi_n:+.4f}]"
        if kind == "answer":
            tops = sorted(b[1] for b in boots)
            line += f"; same first choice {100 * point[1]:+.1f} points [{100 * tops[250]:+.1f}, {100 * tops[9749]:+.1f}]"
        print(line)


def cmd_score(fixture: Path, model: Path, out: Path, nll_path: Path, label: str) -> None:
    tok = ErgoTokenizer(model)
    rows = rows_of(fixture)
    meta = [l.rstrip("\n").split("\t") for l in list(open(out / "rows.tsv"))[1:]]
    by_req: dict[int, dict[int, tuple[int, float, int]]] = {}
    for line in list(open(nll_path))[1:]:
        r, pos, cur, nxt, nll, best = line.split()
        by_req.setdefault(int(r), {})[int(pos)] = (int(nxt), float(nll), int(best))
    acc = {}
    def add(group: str, kind: str, key: str, v: float) -> None:
        for g in (group, "all"):
            d = acc.setdefault((g, kind), {})
            d[key] = d.get(key, 0.0) + v
    unaligned, unmapped, alts_total = [], 0, 0
    for ri, ((name, pf, cf, lf), (mname, plen, tlen, _)) in enumerate(zip(rows, meta)):
        assert name == mname
        plen, tlen = int(plen), int(tlen)
        target = tok.encode(cf.read_text(encoding="utf-8"))
        group = "short" if int(name[5:8]) < 100 else "long"
        kind = "reasoning" if name.endswith("reasoning") else "answer"
        pos_scores = by_req.get(ri, {})
        local = []
        for i in range(tlen):
            nxt, nll, best = pos_scores[plen - 1 + i]
            if nxt != target[i]:
                raise SystemExit(f"{name}: position {plen - 1 + i} has next token {nxt}, the target's is {target[i]}")
            local.append((nll, best))
            add(group, kind, "nll", nll)
            add(group, kind, "tokens", 1)
        if kind != "answer" or lf is None:
            continue
        pos = json.loads(lf.read_text(encoding="utf-8"))["choices"][0]["logprobs"]["content"]
        aligned = len(pos) == tlen and all(bytes(p["bytes"]) == token_bytes(tok, target[i]) for i, p in enumerate(pos))
        if not aligned:
            unaligned.append(name)
            continue
        for i, p in enumerate(pos):
            nll, best = local[i]
            if math.isfinite(p["logprob"]):
                add(group, kind, "aligned", 1)
                add(group, kind, "aligned_nll", nll)
                add(group, kind, "hosted_nll", -p["logprob"])
            alts = p.get("top_logprobs") or []
            alts_total += len(alts)
            top = max((a["logprob"] for a in alts), default=-math.inf)
            ref = -1
            for a in alts:
                t = alt_token(tok, bytes(a["bytes"]))
                if t < 0:
                    unmapped += 1
                if a["logprob"] != top:
                    continue
                if t >= 0 and (ref < 0 or t == best):
                    ref = t
            if ref >= 0:
                add(group, kind, "top1_count", 1)
                add(group, kind, "top1_match", 1 if ref == best else 0)
    print(f"| {label} | Short | Long | All |")
    print("|---|---|---|---|")
    def cell(g: str, f) -> str:
        return f(acc.get((g, "reasoning"), {}), acc.get((g, "answer"), {}))
    lines = [
        ("Opening tokens", lambda r, a: f"{int(r.get('tokens', 0)):,}"),
        ("Opening PPL", lambda r, a: f"{math.exp(r['nll'] / r['tokens']):.3f}"),
        ("Answer tokens", lambda r, a: f"{int(a.get('tokens', 0)):,}"),
        ("Answer PPL", lambda r, a: f"{math.exp(a['nll'] / a['tokens']):.3f}"),
        ("Hosted answer PPL", lambda r, a: f"{math.exp(a['hosted_nll'] / a['aligned']):.3f}"),
        ("Same first-choice answer token", lambda r, a: f"{int(a['top1_match'])}/{int(a['top1_count'])} ({100 * a['top1_match'] / a['top1_count']:.1f}%)"),
        ("Extra nats per answer token", lambda r, a: f"{(a['aligned_nll'] - a['hosted_nll']) / a['aligned']:.3f}"),
    ]
    for title, f in lines:
        print(f"| {title} | {cell('short', f)} | {cell('long', f)} | {cell('all', f)} |")
    print(f"\nanswer rows without aligned hosted log probabilities: {unaligned or 'none'}; hosted alternatives that map to "
          f"no single token: {unmapped} of {alts_total}")


def main() -> int:
    a = sys.argv[1:]
    if len(a) >= 4 and a[0] == "requests":
        cmd_requests(Path(a[1]), Path(a[2]), Path(a[3]))
        return 0
    if len(a) >= 5 and a[0] == "paired":
        cmd_paired(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]), a[5] if len(a) > 5 else "this run")
        return 0
    if len(a) >= 5 and a[0] == "score":
        cmd_score(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]), a[5] if len(a) > 5 else "this run")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
