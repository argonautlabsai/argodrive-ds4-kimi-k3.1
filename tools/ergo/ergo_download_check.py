#!/usr/bin/env python3
"""The file lists behind `./download_model.sh ergo-2bit` and `./download_model.sh ergo`.

  ergo_download_check.py files  LIST          the paths to fetch, one a line
  ergo_download_check.py space  LIST DIR      is there room in DIR for what is still missing (and the 16 GiB
                                              ergo-transposed.bin the first run writes beside the model)?
  ergo_download_check.py verify LIST DIR [--sha256]
                                              is every file there with its size (and, with --sha256, its SHA-256)?

LIST is a tab-separated file (path, bytes, sha256 or -) such as tools/ergo/ergo-2bit-files.tsv. Standard library
only. Exit status 0 when all is well, 1 otherwise, with the reason on stderr.
"""

import hashlib
import os
import shutil
import sys

GIB = 1 << 30
TRANSPOSED = "ergo-transposed.bin"
TRANSPOSED_BYTES = 16 * GIB  # written by the first run of ds4-ergo / ds4-ergo-cuda next to the model


def read_list(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            name, size, sha = line.rstrip("\n").split("\t")
            rows.append((name, int(size), sha))
    if not rows:
        sys.exit(f"{path}: no files listed")
    return rows


def have(directory, name):
    """The size of DIR/name if it is there, else -1."""
    try:
        return os.path.getsize(os.path.join(directory, name))
    except OSError:
        return -1


def cmd_space(rows, directory):
    missing = sum(size for name, size, _ in rows if have(directory, name) != size)
    if have(directory, TRANSPOSED) < 0:
        missing += TRANSPOSED_BYTES
    needed = missing + GIB
    probe = os.path.abspath(directory)
    while not os.path.exists(probe):
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    if free < needed:
        sys.exit(f"Not enough disk space in {directory}: {needed / GIB:.1f} GiB needed (the files still missing, "
                 f"the 16 GiB {TRANSPOSED} the first run writes, 1 GiB spare), {free / GIB:.1f} GiB free. "
                 "Set DS4_GGUF_DIR to a directory on a larger drive.")
    print(f"Disk space: {needed / GIB:.1f} GiB needed, {free / GIB:.1f} GiB free.")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(64 << 20)
            if not block:
                return h.hexdigest()
            h.update(block)


def cmd_verify(rows, directory, check_sha):
    bad = []
    for name, size, sha in rows:
        got = have(directory, name)
        if got < 0:
            bad.append(f"missing: {name}")
        elif got != size:
            bad.append(f"wrong size: {name} ({got} bytes, expected {size})")
        elif check_sha and sha != "-":
            print(f"SHA-256: {name}", flush=True)
            if sha256_of(os.path.join(directory, name)) != sha:
                bad.append(f"SHA-256 differs: {name}")
    if bad:
        for line in bad[:20]:
            print(line, file=sys.stderr)
        if len(bad) > 20:
            print(f"... and {len(bad) - 20} more", file=sys.stderr)
        sys.exit(f"{len(bad)} of {len(rows)} files are not right in {directory}. "
                 "Run the same download command again: the files already complete are kept.")
    total = sum(size for _, size, _ in rows)
    what = "sizes and SHA-256" if check_sha else "sizes"
    print(f"All {len(rows)} files present, {total / GIB:.1f} GiB ({what} checked).")


def main(argv):
    if len(argv) < 3 or argv[1] not in ("files", "space", "verify"):
        sys.exit(__doc__)
    rows = read_list(argv[2])
    if argv[1] == "files":
        for name, _, _ in rows:
            print(name)
    elif len(argv) < 4:
        sys.exit(__doc__)
    elif argv[1] == "space":
        cmd_space(rows, argv[3])
    else:
        cmd_verify(rows, argv[3], "--sha256" in argv[4:])


if __name__ == "__main__":
    main(sys.argv)
