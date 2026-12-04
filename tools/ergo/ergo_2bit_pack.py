#!/usr/bin/env python3
"""The 2-bit variant's model directories, from the released shards and ergo-quantize's output (Q2_DIR: layer-NN.q2,
every expert of a layer in 2 bits, and layer-NN.tsv, its calibration tokens and errors). Standard library only.

  ergo_2bit_pack.py index MODEL_DIR Q2_DIR OUT_DIR [--keep F] [--keep-layers A-B,C-D] [--rank tokens|weight|damage]
      A directory to run and measure: links to MODEL_DIR's files, and OUT_DIR/experts/index.json that takes the
      kept experts from the released shards (their four planes where they are) and every other expert from Q2_DIR.
  ergo_2bit_pack.py pack MODEL_DIR Q2_DIR OUT_DIR [the same options] [--shard-gib 5]
      The model as it is published: every tensor of the release except the routed experts, byte for byte, in
      safetensors shards with their own model.safetensors.index.json; the experts in OUT_DIR/experts/layer-NN.bin
      (each expert's blob at a multiple of 4096 bytes: the released MXFP4 bytes of a kept expert, the 2-bit bytes of
      the others) with experts/index.json; config, tokenizer and chat template copied.

Which experts keep their released MXFP4 bytes: --keep F, the fraction of all 16,128 with the most calibration tokens
(--rank tokens, the default), the largest sum of route weights (weight), or the largest tokens * squared error of
their 2-bit form (damage); and every expert of the layers --keep-layers names. --layers N (tests): only the experts
of layers 1 .. N - 1, for the engine's --layers N (pack: and only the dense tensors of layers 0 .. N - 1).
--missing-kept (index only): a layer the quantizer has not finished
is kept whole as released (a partial variant, while the quantizer runs). --mxfp4-matrix up|down (index only): that
matrix of every 2-bit expert is read as released, the other in 2 bits (to measure which matrix costs what).
--only L:E,... (index only): every expert as released but these (the smallest change, to measure the noise floor).
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

N_LAYER, N_EXPERT, HID, FF = 64, 256, 8192, 4096
UP_NIB, UP_SC, DN_NIB, DN_SC = FF * HID // 2, FF * HID // 32, HID * FF // 2, HID * FF // 32
MXFP4_BYTES = UP_NIB + UP_SC + DN_NIB + DN_SC
TYPE_BYTES = {  # bytes of an up [4096][8192] and a down [8192][4096] matrix of each type
    "mxfp4": (UP_NIB + UP_SC, DN_NIB + DN_SC),
    "iq2_xxs": (FF * (HID // 256) * 66, HID * (FF // 256) * 66),
    "q2_k": (FF * (HID // 256) * 84, HID * (FF // 256) * 84),
}
PLANES = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")
PLANE_BYTES = (UP_NIB, UP_SC, DN_NIB, DN_SC)
EXPERT_TENSORS = {f"layers.{il}.feed_forward.{p}" for il in range(1, N_LAYER) for p in PLANES}
ALIGN = 4096
LAYERS = N_LAYER        # --layers N, for tests: only layers 1 .. N - 1 (the engine's --layers N)


def safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def model_tensors(model_dir: Path) -> dict[str, tuple[Path, int, dict]]:
    """name -> (shard, data0, entry) for every tensor of the release"""
    out = {}
    for shard in sorted(model_dir.glob("model-*-of-*.safetensors")):
        data0, header = safetensors_header(shard)
        for name, entry in header.items():
            if name != "__metadata__":
                out[name] = (shard, data0, entry)
    return out


def layer_stats(q2_dir: Path, il: int) -> list[dict]:
    rows = []
    with (q2_dir / f"layer-{il:02d}.tsv").open() as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            v = dict(zip(head, line.rstrip("\n").split("\t")))
            rows.append(v)
    by_e = {int(r["expert"]): r for r in rows}
    if len(by_e) != N_EXPERT:
        raise SystemExit(f"{q2_dir}/layer-{il:02d}.tsv has {len(by_e)} experts, not {N_EXPERT}")
    return [by_e[e] for e in range(N_EXPERT)]


def ranges(text: str) -> set[int]:
    out: set[int] = set()
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def choose(q2_dir: Path, keep: float, keep_layers: set[int], rank: str, missing_kept: bool) -> tuple[set[tuple[int, int]], dict, dict]:
    stats, types = {}, {}
    for il in range(1, LAYERS):
        if missing_kept and not (q2_dir / f"layer-{il:02d}.done").exists():
            keep_layers = keep_layers | {il}
            stats[il] = [{"tokens": "0", "weight_sum": "0", "up_err_imp": "0", "down_err_imp": "0"} for _ in range(N_EXPERT)]
            types[il] = ("iq2_xxs", "q2_k")
            continue
        stats[il] = layer_stats(q2_dir, il)
        done = (q2_dir / f"layer-{il:02d}.done").read_text().split()
        types[il] = (done[0], done[1])
    score = []
    for il, rows in stats.items():
        for e, r in enumerate(rows):
            tokens, weight = int(r["tokens"]), float(r["weight_sum"])
            damage = tokens * (float(r["up_err_imp"]) ** 2 + float(r["down_err_imp"]) ** 2)
            key = {"tokens": (tokens, weight), "weight": (weight, tokens), "damage": (damage, tokens)}[rank]
            score.append((key, -il, -e))
    score.sort(reverse=True)
    n_keep = int(round(keep * (LAYERS - 1) * N_EXPERT))
    kept = {(-il, -e) for _, il, e in score[:n_keep]}
    kept |= {(il, e) for il in keep_layers for e in range(N_EXPERT)}
    if ONLY:                                    # --only L:E,...: every expert kept but these
        kept = {(il, e) for il in range(1, LAYERS) for e in range(N_EXPERT)} - ONLY
    return kept, stats, types


ONLY: set[tuple[int, int]] = set()     # --only L:E,...: only these experts in 2 bits (to measure the smallest change)
MXFP4_MATRIX = ""       # --mxfp4-matrix up|down: that matrix of every 2-bit expert as released (for measuring)


def expert_entry(il: int, e: int, kept: bool, stats: dict, types: dict) -> dict:
    r = stats[il][e]
    entry = {"layer": il, "expert": e}
    if kept:
        entry.update({"up": "mxfp4", "down": "mxfp4"})
    else:
        entry.update({"up": "mxfp4" if MXFP4_MATRIX == "up" else types[il][0], "down": "mxfp4" if MXFP4_MATRIX == "down" else types[il][1],
                      "err": [round(float(r["up_err_imp"]), 5), round(float(r["down_err_imp"]), 5)]})
    entry["tokens"] = int(r["tokens"])
    return entry


def index_header(files: list[str], note: str) -> dict:
    return {
        "format": "ergo-argodrive-experts", "version": 1,
        "about": "Amazon Ergo's routed experts, 63 layers x 256. Each entry: the types of the expert's up [4096][8192] and down "
                 "[8192][4096] matrices, and 'parts': [file, offset, bytes] ranges whose bytes, one after the other, are the up "
                 "matrix and then the down matrix. mxfp4: codes [rows][cols/2] then scales [rows][cols/32] (as released); "
                 "iq2_xxs, q2_k: GGML's block_iq2_xxs (66 bytes) and block_q2_K (84 bytes) for 256 elements of a row. "
                 "'tokens': the expert's calibration tokens; 'err': the 2-bit matrices' relative error against MXFP4, "
                 "weighted by input importance. " + note,
        "files": files,
    }


def write_index(path: Path, header: dict, entries: list[dict]) -> None:
    with path.open("w") as f:
        f.write(json.dumps(header, indent=1)[:-2] + ',\n "experts": [\n')
        f.write(",\n".join(json.dumps(x, separators=(",", ":")) for x in entries))
        f.write("\n ]\n}\n")


def do_index(model_dir: Path, q2_dir: Path, out: Path, kept: set, stats: dict, types: dict) -> float:
    tensors = model_tensors(model_dir)
    (out / "experts").mkdir(parents=True, exist_ok=True)
    for p in model_dir.iterdir():
        link = out / p.name
        if p.is_file() and not link.exists():
            link.symlink_to(p.resolve())
    files: list[str] = []
    file_no: dict[str, int] = {}

    def fno(name: str) -> int:
        if name not in file_no:
            file_no[name] = len(files)
            files.append(name)
        return file_no[name]

    entries, total = [], 0
    for il in range(1, LAYERS):
        q2 = str((q2_dir / f"layer-{il:02d}.q2").resolve())
        blob = sum(TYPE_BYTES[t][i] for i, t in enumerate(types[il]))
        for e in range(N_EXPERT):
            x = expert_entry(il, e, (il, e) in kept, stats, types)
            if (il, e) in kept:
                parts = []
                for plane, nbytes in zip(PLANES, PLANE_BYTES):
                    shard, data0, entry = tensors[f"layers.{il}.feed_forward.{plane}"]
                    parts.append([fno("../" + shard.name), data0 + entry["data_offsets"][0] + e * nbytes, nbytes])
                x["parts"] = parts
                total += MXFP4_BYTES
            elif MXFP4_MATRIX:
                up_b = TYPE_BYTES[types[il][0]][0]
                parts = []
                for plane, nbytes in zip(PLANES, PLANE_BYTES):
                    if (plane.startswith("up") and MXFP4_MATRIX == "up") or (plane.startswith("down") and MXFP4_MATRIX == "down"):
                        shard, data0, entry = tensors[f"layers.{il}.feed_forward.{plane}"]
                        parts.append([fno("../" + shard.name), data0 + entry["data_offsets"][0] + e * nbytes, nbytes])
                q2_part = [fno(q2), e * blob, up_b] if MXFP4_MATRIX == "down" else [fno(q2), e * blob + up_b, blob - up_b]
                x["parts"] = [q2_part] + parts if MXFP4_MATRIX == "down" else parts + [q2_part]
                total += sum(p[2] for p in x["parts"])
            else:
                x["parts"] = [[fno(q2), e * blob, blob]]
                total += blob
            entries.append(x)
    write_index(out / "experts" / "index.json", index_header(files, "This index is a measuring variant: kept experts are read from the released shards."), entries)
    return total


def copy_range(src, dst, n: int) -> None:
    while n:
        b = src.read(min(n, 64 << 20))
        if not b:
            raise SystemExit("a source ended early")
        dst.write(b)
        n -= len(b)


def do_pack(model_dir: Path, q2_dir: Path, out: Path, kept: set, stats: dict, types: dict, shard_gib: float) -> float:
    tensors = model_tensors(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experts").mkdir(exist_ok=True)
    # the dense tensors, in the release's order, byte for byte
    def wanted(n: str) -> bool:                        # --layers N (tests): the dense tensors of layers N and on are left out
        if n in EXPERT_TENSORS:
            return False
        return not (n.startswith("layers.") and int(n.split(".")[1]) >= LAYERS)
    names = [n for n in sorted(tensors, key=lambda n: (tensors[n][0].name, tensors[n][2]["data_offsets"][0])) if wanted(n)]
    shards, cur, size = [], [], 0
    for n in names:
        nb = tensors[n][2]["data_offsets"][1] - tensors[n][2]["data_offsets"][0]
        if cur and size + nb > shard_gib * (1 << 30):
            shards.append(cur)
            cur, size = [], 0
        cur.append(n)
        size += nb
    if cur:
        shards.append(cur)
    weight_map = {}
    for i, group in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        header, at = {"__metadata__": {"format": "pt", "note": "Amazon Ergo's tensors as released, without the routed experts (experts/)"}}, 0
        for n in group:
            e = tensors[n][2]
            nb = e["data_offsets"][1] - e["data_offsets"][0]
            header[n] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [at, at + nb]}
            at += nb
            weight_map[n] = fname
        hj = json.dumps(header, separators=(",", ":")).encode()
        hj += b" " * ((8 - (8 + len(hj)) % 8) % 8)          # the data starts on 8 bytes, as the release's does
        tmp = out / (fname + ".part")
        with tmp.open("wb") as f:
            f.write(struct.pack("<Q", len(hj)) + hj)
            for n in group:
                shard, data0, e = tensors[n]
                with shard.open("rb") as s:
                    s.seek(data0 + e["data_offsets"][0])
                    copy_range(s, f, e["data_offsets"][1] - e["data_offsets"][0])
        tmp.rename(out / fname)
        print(f"{fname}: {len(group)} tensors", flush=True)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": sum(
        tensors[n][2]["data_offsets"][1] - tensors[n][2]["data_offsets"][0] for n in names)}, "weight_map": weight_map}, indent=1))
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                 "chat_template.jinja", "LICENSE.md"):
        if (model_dir / name).exists():
            (out / name).write_bytes((model_dir / name).read_bytes())
    # the experts
    entries, files, total = [], [], 0
    for il in range(1, LAYERS):
        fname = f"layer-{il:02d}.bin"
        files.append(fname)
        blob = sum(TYPE_BYTES[t][i] for i, t in enumerate(types[il]))
        tmp = out / "experts" / (fname + ".part")
        with tmp.open("wb") as f, (q2_dir / f"layer-{il:02d}.q2").open("rb") as q:
            for e in range(N_EXPERT):
                x = expert_entry(il, e, (il, e) in kept, stats, types)
                at = f.tell()
                if (il, e) in kept:
                    for plane, nbytes in zip(PLANES, PLANE_BYTES):
                        shard, data0, te = tensors[f"layers.{il}.feed_forward.{plane}"]
                        with shard.open("rb") as s:
                            s.seek(data0 + te["data_offsets"][0] + e * nbytes)
                            copy_range(s, f, nbytes)
                    n = MXFP4_BYTES
                else:
                    q.seek(e * blob)
                    copy_range(q, f, blob)
                    n = blob
                f.write(b"\0" * ((ALIGN - n % ALIGN) % ALIGN))
                x["parts"] = [[il - 1, at, n]]
                entries.append(x)
                total += n
        tmp.rename(out / "experts" / fname)
        print(f"experts/{fname}: {sum(1 for e in range(N_EXPERT) if (il, e) in kept)} experts kept as released", flush=True)
    write_index(out / "experts" / "index.json", index_header(files, ""), entries)
    return total


def main() -> int:
    a = sys.argv[1:]
    if len(a) < 4 or a[0] not in ("index", "pack"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, model_dir, q2_dir, out = a[0], Path(a[1]), Path(a[2]), Path(a[3])
    opts = {"--keep": "0", "--keep-layers": "", "--rank": "tokens", "--shard-gib": "5", "--layers": str(N_LAYER), "--mxfp4-matrix": "", "--only": ""}
    missing_kept = "--missing-kept" in a
    a = [x for x in a if x != "--missing-kept"]
    for i in range(4, len(a), 2):
        if a[i] not in opts:
            raise SystemExit(f"unknown option {a[i]}")
        opts[a[i]] = a[i + 1]
    global LAYERS, MXFP4_MATRIX, ONLY
    LAYERS = int(opts["--layers"])
    MXFP4_MATRIX = opts["--mxfp4-matrix"]
    ONLY = {(int(x.split(":")[0]), int(x.split(":")[1])) for x in filter(None, opts["--only"].split(","))}
    if MXFP4_MATRIX not in ("", "up", "down") or (MXFP4_MATRIX and mode == "pack"):
        raise SystemExit("--mxfp4-matrix is up or down, and for index only")
    if missing_kept and mode == "pack":
        raise SystemExit("--missing-kept is for index only")
    kept, stats, types = choose(q2_dir, float(opts["--keep"]), ranges(opts["--keep-layers"]), opts["--rank"], missing_kept)
    if mode == "index":
        total = do_index(model_dir, q2_dir, out, kept, stats, types)
    else:
        total = do_pack(model_dir, q2_dir, out, kept, stats, types, float(opts["--shard-gib"]))
    dense = sum(e["data_offsets"][1] - e["data_offsets"][0] for n, (_, _, e) in model_tensors(model_dir).items() if n not in EXPERT_TENSORS)
    tokens = sum(int(stats[il][e]["tokens"]) for il in stats for e in range(N_EXPERT))
    kept_tokens = sum(int(stats[il][e]["tokens"]) for il, e in kept)
    print(f"{len(kept)} of {(LAYERS - 1) * N_EXPERT} experts kept as released ({100 * kept_tokens / max(tokens, 1):.1f} % of the "
          f"calibration's expert uses); experts {total / (1 << 30):.1f} GiB, the rest {dense / (1 << 30):.1f} GiB, in all {(total + dense) / (1 << 30):.1f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
