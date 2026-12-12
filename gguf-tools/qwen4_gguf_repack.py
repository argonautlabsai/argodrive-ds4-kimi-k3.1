#!/usr/bin/env python3
"""Lay out llama.cpp's Qwen 4 GGUF (ggml-org/Qwen4-35B-A3B-GGUF, arch qwen4exp) the way the DS4 Qwen graph reads it.
Every value stays the file's own:

  - every quantized tensor (Q4_K, Q6_K, Q5_0, ...) is copied byte for byte;
  - llama.cpp's merged projections are split back into their parts by rows, byte for byte:
      attn_qkv_gate -> attn_qkv + attn_gate, ssm_beta_alpha -> ssm_beta + ssm_alpha,
      hc_{attn,ffn}_down_inject -> hc_{attn,ffn}_down + hc_{attn,ffn}_inject
    (llama.cpp writes [first; second] along the output rows and reads them back as two views);
  - BF16 matrices are written as F16 where every value converts exactly (checked), else as F32; ssm_alpha/ssm_beta
    and ple_conv1d are F32 (as in the DS4 Flash Next layout); a BF16 -> F32 widening is always exact;
  - the n-gram table (per_layer_token_embd, Q5_0 in Q4_K_M) moves to the end of the file, page aligned (the DS4
    loader keeps it off the weight map and reads rows from the drive);
  - with --mtp, the MTP sidecar's block (blk.<n_layer>) is appended and block_count / nextn_predict_layers /
    attention.compress_ratios are taken from the sidecar; its token_embd and output must equal the main file's.

Each output tensor is hashed while written and re-read after fsync; every converted tensor is checked against the
source after conversion. Usage:
  qwen4_gguf_repack.py --model Qwen4-35B-A3B-Q4_K_M.gguf --mtp mtp-Qwen4-35B-A3B-Q4_K_M.gguf --out out.gguf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_pack_to_qwen4exp import Reader, kv_bytes, w_str  # noqa: E402

T_F32, T_F16, T_Q5_0, T_Q8_0, T_Q4_K, T_Q6_K, T_BF16 = 0, 1, 6, 8, 12, 14, 30
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 6: (32, 22), 8: (32, 34), 10: (256, 84), 11: (256, 110),
          12: (256, 144), 13: (256, 176), 14: (256, 210), 24: (1, 1), 30: (1, 2), 39: (32, 17)}
NGRAM = "per_layer_token_embd.weight"
MERGES = {  # merged name suffix -> ((first name, rows key), (second name, rows key))
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight"),
    "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight"),
    "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight"),
}
F32_ALWAYS = ("ssm_beta.weight", "ssm_alpha.weight", "ple_conv1d.weight")


def row_bytes(kind: int, n: int) -> int:
    block, size = BLOCKS[kind]
    if n % block:
        raise ValueError(f"row of {n} values is not a whole number of type-{kind} blocks")
    return n // block * size


def tensor_bytes(kind: int, dims: list[int]) -> int:
    return row_bytes(kind, dims[0]) * math.prod(dims[1:])


class Src:
    """one source tensor or a row range of one"""
    def __init__(self, reader: Reader, path: Path, name: str, rows: tuple[int, int] | None = None):
        kind, dims, off = reader.tensors[name]
        self.path, self.name, self.kind = path, name, kind
        rb = row_bytes(kind, dims[0])
        n_rows = math.prod(dims[1:])
        r0, r1 = rows if rows else (0, n_rows)
        if not 0 <= r0 < r1 <= n_rows or (rows and len(dims) != 2):
            raise ValueError(f"bad row range {rows} of {name} {dims}")
        self.dims = [dims[0], r1 - r0] if rows else list(dims)
        self.offset = reader.data_start + off + r0 * rb
        self.bytes = (r1 - r0) * rb

    def read(self) -> bytes:
        with self.path.open("rb") as f:
            f.seek(self.offset)
            b = f.read(self.bytes)
        if len(b) != self.bytes:
            raise ValueError(f"truncated source {self.name}")
        return b


def bf16_to(kind_out: int, raw: bytes, what: str) -> bytes:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    f = u.view(np.float32)
    if not np.isfinite(f).all():
        raise ValueError(f"{what}: non-finite BF16 value")
    if kind_out == T_F32:
        return f.astype("<f4").tobytes()
    h = f.astype(np.float16)
    if not np.array_equal(h.astype(np.float32).view(np.uint32), u):
        raise ValueError(f"{what}: not exact in F16")
    return h.astype("<f2").tobytes()


def f16_exact(raw: bytes) -> bool:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    f = u.view(np.float32)
    with np.errstate(over="ignore"):
        h = f.astype(np.float16)
    return bool(np.isfinite(f).all() and np.array_equal(h.astype(np.float32).view(np.uint32), u))


KEEP_BF16 = False   # --bf16 keep: BF16 matrices stay BF16 (CUDA reads them; Metal's hc kernels do not yet)


def plan_file(reader: Reader, path: Path, only_block: int | None, skip: set[str]):
    """-> list of (out name, out kind, out dims, Src, convert kind or None)"""
    out = []
    for name in reader.tensors:
        if name in skip:
            continue
        if only_block is not None and not name.startswith(f"blk.{only_block}."):
            continue
        kind, dims, _ = reader.tensors[name]
        suffix = name.split(".", 2)[2] if name.startswith("blk.") else name
        prefix = name[: len(name) - len(suffix)]
        if suffix in MERGES:
            a, b = MERGES[suffix]
            n_b = int(reader.kv["qwen4exp.hyper_connection.count"]) if suffix.startswith("hc_") else \
                (dims[1] // 2 if suffix.startswith("ssm_") else None)
            if suffix == "attn_qkv_gate.weight":
                n_b = int(reader.kv["qwen4exp.ssm.inner_size"])   # gate rows = value heads x head dim
            n_a = dims[1] - n_b
            parts = [(prefix + a, Src(reader, path, name, (0, n_a))), (prefix + b, Src(reader, path, name, (n_a, dims[1])))]
        else:
            parts = [(name, Src(reader, path, name))]
        for pname, src in parts:
            conv = None
            okind = src.kind
            if src.kind == T_BF16 and len(src.dims) >= 2:
                if pname.endswith(F32_ALWAYS):
                    okind, conv = T_F32, T_F32
                elif KEEP_BF16:
                    okind, conv = T_BF16, None
                else:
                    okind = T_F16 if f16_exact(src.read()) else T_F32
                    conv = okind
            elif src.kind == T_BF16:
                okind, conv = T_F32, T_F32
            out.append((pname, okind, src.dims, src, conv))
    return out


def sha_file_range(path: Path, offset: int, size: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        while size:
            b = f.read(min(size, 16 << 20))
            if not b:
                raise ValueError("short read")
            h.update(b)
            size -= len(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--mtp", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan", action="store_true", help="print the plan only")
    ap.add_argument("--bf16", choices=("widen", "keep"), default="widen",
                    help="BF16 matrices: widen = exact F16 or F32 (any backend); keep = as stored (CUDA)")
    args = ap.parse_args()
    global KEEP_BF16
    KEEP_BF16 = args.bf16 == "keep"

    main_r = Reader(str(args.model))
    if main_r.kv.get("general.architecture") != "qwen4exp":
        sys.exit("not a qwen4exp GGUF")
    n_layer = int(main_r.kv["qwen4exp.block_count"])
    if NGRAM not in main_r.tensors:
        sys.exit("the model has no n-gram table")
    if main_r.tensors[NGRAM][0] not in (T_BF16, T_Q5_0, 24):   # the n-gram rows the engine reads: BF16, Q5_0, 8-bit rows
        sys.exit(f"the model's n-gram table is GGUF type {main_r.tensors[NGRAM][0]}, which the engine does not read "
                 "(BF16, Q5_0 or 8-bit rows); make a BF16 one from the original weights with "
                 "gguf-tools/qwen4_native_ngrams.py first (tools/qwen4/README.md, 'Getting the model ready')")
    plan = plan_file(main_r, args.model, None, {NGRAM})
    kv = {k: (main_r.kv_types[k], v) for k, v in main_r.kv.items()}
    mtp_r = None
    if args.mtp:
        mtp_r = Reader(str(args.mtp))
        if mtp_r.kv.get("general.architecture") != "qwen4exp" or int(mtp_r.kv.get("qwen4exp.nextn_predict_layers", 0)) != 1:
            sys.exit("the MTP file is not a one-block qwen4exp MTP GGUF")
        if int(mtp_r.kv["qwen4exp.block_count"]) != n_layer + 1:
            sys.exit("the MTP file's block count does not follow the model's")
        for shared in ("token_embd.weight", "output.weight"):
            a = Src(main_r, args.model, shared)
            b = Src(mtp_r, args.mtp, shared)
            if (a.kind, a.dims) != (b.kind, b.dims) or \
                    sha_file_range(args.model, a.offset, a.bytes) != sha_file_range(args.mtp, b.offset, b.bytes):
                sys.exit(f"the MTP file's {shared} differs from the model's: not supported")
        for k in mtp_r.kv:   # metadata keys only the sidecar has
            if k not in kv:
                kv[k] = (mtp_r.kv_types[k], mtp_r.kv[k])
        for k in ("qwen4exp.block_count", "qwen4exp.nextn_predict_layers", "qwen4exp.attention.compress_ratios",
                  "qwen4exp.attention.recurrent_layers"):
            if k in mtp_r.kv:
                kv[k] = (mtp_r.kv_types[k], mtp_r.kv[k])
        plan += plan_file(mtp_r, args.mtp, n_layer, set())
    ng = Src(main_r, args.model, NGRAM)
    kv["ds4.qwen4.repack.source"] = (8, args.model.name + (" + " + args.mtp.name if args.mtp else ""))
    kv["ds4.qwen4.repack.note"] = (8, "quantized tensors byte-identical; merged projections split by rows; " +
                                   ("BF16 matrices kept (alpha/beta, ple_conv1d widened to F32)" if KEEP_BF16 else
                                    "BF16 matrices as exact F16 or F32") + "; n-gram table last")

    if args.plan:
        from collections import Counter
        c = Counter((n.split(".", 2)[2] if n.startswith("blk.") else n, k, conv) for n, k, d, s, conv in plan)
        for (n, k, conv), cnt in sorted(c.items()):
            print(f"{cnt:3d} x {n:32s} type {k}{'  (from BF16)' if conv is not None else ''}")
        print("n-gram", ng.kind, ng.dims)
        return

    alignment = int(main_r.kv.get("general.alignment", 32))
    align = lambda n, a=alignment: (n + a - 1) // a * a  # noqa: E731
    layout, off = [], 0
    for name, kind, dims, src, conv in plan:
        size = tensor_bytes(kind, dims)
        layout.append((name, kind, dims, off, size, src, conv))
        off = align(off + size)
    prefix = b"GGUF" + struct.pack("<IQQ", 3, len(layout) + 1, len(kv))
    prefix += b"".join(kv_bytes(k, t, v) for k, (t, v) in kv.items())

    def header(ng_off: int) -> bytes:
        h = bytearray(prefix)
        for name, kind, dims, pos in [(a, b, c, d) for a, b, c, d, *_ in layout] + [(NGRAM, ng.kind, ng.dims, ng_off)]:
            h += w_str(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
            h += struct.pack("<IQ", kind, pos)
        return bytes(h)

    data_start = align(len(header(0)))
    page = max(65536, alignment)
    table_start = (data_start + off + page - 1) // page * page
    total = table_start + ng.bytes
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(str(args.out) + ".incomplete")
    if args.out.exists() or pending.exists():
        sys.exit("output exists")
    if shutil.disk_usage(args.out.parent).free < total + (8 << 30):
        sys.exit("not enough disk space (8 GiB reserve)")
    records = []
    t0 = time.time()
    with pending.open("xb") as dst:
        dst.write(header(table_start - data_start))
        for i, (name, kind, dims, pos, size, src, conv) in enumerate(layout):
            raw = src.read()
            data = raw if conv is None else bf16_to(conv, raw, name)
            if len(data) != size:
                raise ValueError(f"{name}: {len(data)} bytes, planned {size}")
            if conv is not None:   # the converted values are the source's
                back = np.frombuffer(data, dtype="<f4" if conv == T_F32 else "<f2").astype(np.float32)
                if not np.array_equal(back.view(np.uint32), np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16):
                    raise ValueError(f"{name}: conversion changed a value")
            dst.seek(data_start + pos)
            dst.write(data)
            records.append(dict(name=name, offset=data_start + pos, bytes=size, type=kind,
                                sha256=hashlib.sha256(data).hexdigest(),
                                source=src.name, source_offset=src.offset,
                                source_sha256=hashlib.sha256(raw).hexdigest() if conv is not None else None))
            if i % 100 == 99:
                print(f"  {i + 1}/{len(layout)} tensors  {time.time() - t0:6.1f} s", flush=True)
        dst.seek(table_start)
        h = hashlib.sha256()
        with args.model.open("rb") as f:
            f.seek(ng.offset)
            left = ng.bytes
            while left:
                b = f.read(min(left, 64 << 20))
                if not b:
                    raise ValueError("truncated n-gram table")
                dst.write(b)
                h.update(b)
                left -= len(b)
        records.append(dict(name=NGRAM, offset=table_start, bytes=ng.bytes, type=ng.kind, sha256=h.hexdigest(),
                            source=NGRAM, source_offset=ng.offset))
        if dst.tell() != total:
            raise ValueError("incorrect assembled size")
        dst.flush()
        os.fsync(dst.fileno())
    print(f"written in {time.time() - t0:.1f} s; verifying", flush=True)
    for rec in records:   # the output holds what was hashed, and copied tensors equal their source bytes
        if sha_file_range(pending, rec["offset"], rec["bytes"]) != rec["sha256"]:
            raise ValueError("output verification failed: " + rec["name"])
        if rec.get("source_sha256") is None:
            srcpath = args.mtp if (args.mtp and rec["name"].startswith(f"blk.{n_layer}.")) else args.model
            if sha_file_range(srcpath, rec["source_offset"], rec["bytes"]) != rec["sha256"]:
                raise ValueError("copied bytes differ from the source: " + rec["name"])
    rr = Reader(str(pending))
    try:
        if rr.tensors[NGRAM][2] != table_start - data_start or (rr.data_start + rr.tensors[NGRAM][2]) % page:
            raise ValueError("n-gram table not where planned")
    finally:
        rr.f.close()
    Path(str(args.out) + ".json").write_text(json.dumps(dict(model=str(args.model), mtp=str(args.mtp) if args.mtp else None,
                                                             bytes=total, tensors=records), indent=1) + "\n")
    pending.rename(args.out)
    print(f"wrote {args.out} ({total / 1e9:.2f} GB) in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
