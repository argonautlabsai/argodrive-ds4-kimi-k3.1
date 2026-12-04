#!/usr/bin/env python3
"""The 2-bit variant's calibration and held-out prompts, from gguf-tools/imatrix/dataset/prompts.jsonl, in Ergo's
chat format (chat_template.jinja: `Label<ctrl0>...<ctrl100>` turns joined by a newline, every assistant turn with
its reasoning block `<ctrl1>...<ctrl2>`, tool calls `<ctrl3>{"name":...,"arguments":...}<ctrl4>`, tool results as
CodeExecutor turns; the generation prompt `Assistant<ctrl0><ctrl1>`, closed with `<ctrl2>` in the records without
reasoning). DeepSeek's tool-call markup in the records is turned into Ergo's; a system turn that names DeepSeek is
replaced by Ergo's default one.

  ergo_calib.py MODEL_DIR OUT_DIR [--calib-tokens 80000] [--heldout-tokens 12000] [--seq 8192] [--heldout-max 3000]
                [--seed 1]

The records are grouped by their source (a document, a task family, a benchmark); about one group in six is held
out, so that held-out prompts come from other documents than the calibration set's (where a category's held-out
groups have too few records, other records of the category that calibration does not use fill its share). Each side takes records category by category
(code review, agent transcripts, prose tasks, translation, maths and science, programming, long context), both
reasoning modes, until its share of tokens is reached; the prompts are then packed into sequences of at most --seq
tokens (whole prompts, one after the other; a held-out prompt is at most --heldout-max tokens). OUT_DIR gets calib.requests and heldout.requests (lines "gen 1 ids
..." for the engine's --serve), heldout.requests also ends with a plain-text request (prose passages, not a chat)
for a perplexity on text, and manifest.json (every record's id, category, mode, tokens and side).
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ergo_tok import DEFAULT_SYSTEM, ErgoTokenizer  # noqa: E402

DATASET = HERE.parent.parent / "gguf-tools" / "imatrix" / "dataset" / "prompts.jsonl"
SHARES = {  # share of the tokens of each side
    "source": 0.22, "agent": 0.18, "language": 0.14, "translation": 0.08, "eval_reasoning": 0.16,
    "programming": 0.06, "general": 0.04, "algorithms": 0.04, "long_context": 0.08,
}
INVOKE = re.compile(r'<｜DSML｜invoke name="([^"]*)">(.*?)</｜DSML｜invoke>', re.S)
PARAM = re.compile(r'<｜DSML｜parameter name="([^"]*)" string="(true|false)">(.*?)</｜DSML｜parameter>', re.S)


def tool_calls(dsml: str) -> str:
    out = []
    for name, body in INVOKE.findall(dsml):
        args = {}
        for pname, is_string, value in PARAM.findall(body):
            if is_string == "true":
                args[pname] = value
            else:
                try:
                    args[pname] = json.loads(value)
                except ValueError:
                    args[pname] = value
        out.append("<ctrl3>" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False, separators=(",", ":")) + "<ctrl4>")
    return "".join(out)


def render(record: dict) -> str:
    labels = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "CodeExecutor"}
    turns = []
    msgs = record["messages"]
    if not any(m["role"] == "system" for m in msgs):
        turns.append("System<ctrl0>" + DEFAULT_SYSTEM + "<ctrl100>")
    for m in msgs:
        role = m["role"]
        content = m.get("content") or ""
        if role == "system" and "DeepSeek" in content:
            content = DEFAULT_SYSTEM
        if role == "assistant":
            body = "<ctrl1>" + (m.get("reasoning") or "") + "<ctrl2>" + content + tool_calls(m.get("dsml") or "")
        else:
            body = content
        turns.append(labels[role] + "<ctrl0>" + body + "<ctrl100>")
    text = "\n".join(turns)
    if msgs[-1]["role"] != "assistant":
        text += "\nAssistant<ctrl0><ctrl1>" + ("" if record["mode"] == "think" else "<ctrl2>")
    return text


def pack(prompts: list[list[int]], limit: int) -> list[list[int]]:
    seqs: list[list[int]] = []
    cur: list[int] = []
    for ids in prompts:
        ids = ids[:limit]
        if cur and len(cur) + len(ids) > limit:
            seqs.append(cur)
            cur = []
        cur = cur + ids
    if cur:
        seqs.append(cur)
    return seqs


def main() -> int:
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir, out_dir = Path(args[0]), Path(args[1])
    opts = {"--calib-tokens": 80000, "--heldout-tokens": 12000, "--seq": 8192, "--heldout-max": 3000, "--seed": 1}
    for i in range(2, len(args), 2):
        opts[args[i]] = int(args[i + 1])
    rng = random.Random(opts["--seed"])
    tok = ErgoTokenizer(model_dir)
    records = [json.loads(line) for line in DATASET.open(encoding="utf-8")]
    groups = sorted({r["category"] + "/" + r["source"].split(":")[0] for r in records})
    held_groups = {g for g in groups if rng.random() < 1 / 6}
    by_cat: dict[tuple[str, bool], list[dict]] = {}
    for r in records:
        held = (r["category"] + "/" + r["source"].split(":")[0]) in held_groups
        by_cat.setdefault((r["category"], held), []).append(r)
    for v in by_cat.values():
        rng.shuffle(v)
    manifest = []
    sides = {}
    for held, total in ((False, opts["--calib-tokens"]), (True, opts["--heldout-tokens"])):
        chosen: list[list[int]] = []
        for cat, share in SHARES.items():
            want, have = int(total * share), 0
            pools = [by_cat.get((cat, held), []), by_cat.get((cat, not held), [])]
            while have < want and (pools[0] or pools[1]):
                # a side whose groups have run out of a category takes the other side's records not used there
                r = (pools[0] or pools[1]).pop()
                ids = tok.encode(render(r))
                if len(ids) > (opts["--heldout-max"] if held else opts["--seq"]):
                    continue
                chosen.append(ids)
                have += len(ids)
                manifest.append({"id": r["id"], "category": cat, "mode": r["mode"], "source": r["source"],
                                 "tokens": len(ids), "side": "heldout" if held else "calibration"})
        rng.shuffle(chosen)
        sides[held] = pack(chosen, opts["--seq"])
    # plain text: prose passages of held-out language records, as text, not a chat
    passages = []
    for r in by_cat.get(("language", True), []) + by_cat.get(("language", False), []):
        m = re.search(r"Passage:\n(.*)", r["messages"][-1]["content"], re.S)
        if m and m.group(1) not in passages:
            passages.append(m.group(1).strip())
        if len(passages) == 12:
            break
    plain = tok.encode("\n\n".join(passages))
    out_dir.mkdir(parents=True, exist_ok=True)
    for held, name in ((False, "calib"), (True, "heldout")):
        with (out_dir / f"{name}.requests").open("w") as f:
            for seq in sides[held]:
                f.write("gen 1 ids " + ",".join(map(str, seq)) + "\n")
            if held:
                f.write("gen 1 ids " + ",".join(map(str, plain)) + "\n")
    summary = {}
    for m in manifest:
        k = m["side"] + "/" + m["category"] + "/" + m["mode"]
        summary[k] = summary.get(k, 0) + m["tokens"]
    (out_dir / "manifest.json").write_text(json.dumps({
        "calibration_sequences": [len(s) for s in sides[False]], "heldout_sequences": [len(s) for s in sides[True]],
        "plain_text_tokens": len(plain), "tokens_by_side_category_mode": summary, "records": manifest}, indent=1))
    print("calibration: %d sequences, %d tokens; held out: %d sequences, %d tokens, and %d tokens of plain text"
          % (len(sides[False]), sum(map(len, sides[False])), len(sides[True]), sum(map(len, sides[True])), len(plain)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
