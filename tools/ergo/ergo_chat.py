#!/usr/bin/env python3
"""A chat with Amazon Ergo on the Metal engine: the reply is printed as it is generated.

  ergo_chat.py MODEL_DIR "message" [options]     one turn
  ergo_chat.py MODEL_DIR [options]               a conversation: a line typed is a turn, an empty line or Ctrl-D ends it

  --system TEXT   the system turn (default: the model's own)
  --max-tokens N  tokens to generate a turn (default 256)
  --no-thinking   close the reasoning block in the prompt
  --mirror DIR    another copy of the shards on another drive (may be given up to three times)
  --engine PATH   the ds4-ergo program (default: the one at the top of this tree)
  --quiet         no engine line per token on stderr

The model reasons first (shown between [thinking] and [answer]) unless --no-thinking is given. Generation is
greedy. In a conversation the engine stays up (ds4-ergo --serve): a turn sends the whole conversation's ids, and the
engine computes only what the turns before did not. The earlier replies are kept with their reasoning, as the model
wrote them, so that everything computed before is used again. The engine's own lines (timings) go to stderr.
"""
from __future__ import annotations

import argparse
import codecs
import os
import subprocess
import sys
from pathlib import Path
from typing import IO, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ergo_tok import DEFAULT_SYSTEM, ErgoTokenizer  # noqa: E402


def print_reply(tok: ErgoTokenizer, ids: Iterable[int], thinking: bool) -> list[int]:
    """Prints a reply as its ids arrive; returns the ids up to and without the stop token."""
    end_think = tok.vocab["<ctrl2>"]
    stops = {tok.vocab["<ctrl100>"], tok.vocab["<eos>"]}
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    reply: list[int] = []
    if thinking:
        print("[thinking]", flush=True)
    for index in ids:
        if index in stops:
            break
        reply.append(index)
        if index == end_think:
            print(decoder.decode(b"", final=True) + "\n[answer]", flush=True)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            continue
        if index in tok.byte_of:
            raw = bytes([tok.byte_of[index]])
        else:
            raw = tok.pieces[index].replace("▁", " ").encode("utf-8")
        text = decoder.decode(raw)
        if text:
            print(text, end="", flush=True)
    print(decoder.decode(b"", final=True), flush=True)
    return reply


def lines_as_ids(stream: IO[str], until_end: bool) -> Iterable[int]:
    """The engine's output, one id to a line; in a conversation a turn's ids end with the line "end"."""
    for line in stream:
        line = line.strip()
        if not line:
            continue
        if line == "end" and until_end:
            return
        if line.startswith("error"):
            raise RuntimeError(f"the engine refused the request: {line}")
        yield int(line)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("message", nargs="?")
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--mirror", action="append", default=[])
    ap.add_argument("--engine", default=str(Path(__file__).resolve().parents[2] / "ds4-ergo"))
    ap.add_argument("--quiet", action="store_true", help="no engine line per token on stderr")
    args = ap.parse_args()

    tok = ErgoTokenizer(Path(args.model_dir))
    thinking = not args.no_thinking
    env = dict(os.environ, DS4_ERGO_QUIET="1") if args.quiet else None
    cmd = [args.engine, args.model_dir]
    for directory in args.mirror:
        cmd += ["--mirror", directory]

    if args.message is not None:                        # one turn
        ids = tok.encode(tok.chat_prompt(args.message, system=args.system, thinking=thinking))
        cmd += ["--ids", ",".join(map(str, ids)), "--gen", str(args.max_tokens), "--stream"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env)
        assert proc.stdout is not None
        print_reply(tok, lines_as_ids(proc.stdout, until_end=False), thinking)
        proc.stdout.close()
        return proc.wait()

    proc = subprocess.Popen(cmd + ["--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    assert proc.stdin is not None and proc.stdout is not None
    end_turn = tok.vocab["<ctrl100>"]
    open_reply = "\nAssistant<ctrl0><ctrl1>" + ("" if thinking else "<ctrl2>")
    ids: list[int] = []
    try:
        while True:
            try:
                message = input("> ").strip()
            except EOFError:
                break
            if not message:
                break
            if not ids:
                ids = tok.encode(tok.chat_prompt(message, system=args.system, thinking=thinking))
            else:
                ids = ids + tok.encode("\nUser<ctrl0>" + message + "<ctrl100>" + open_reply)
            proc.stdin.write(f"gen {args.max_tokens} ids {','.join(map(str, ids))}\n")
            proc.stdin.flush()
            turn = lines_as_ids(proc.stdout, until_end=True)
            reply = print_reply(tok, turn, thinking)
            for _ in turn:                              # what is left of the turn's lines after a stop token, up to "end"
                pass
            ids = ids + reply + [end_turn]
    finally:
        proc.stdin.close()
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
