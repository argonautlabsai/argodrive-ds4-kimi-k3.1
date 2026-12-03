#!/usr/bin/env python3
"""Amazon Ergo tokenizer in plain Python (standard library only): the check for the engine's own tokenizer.

Ergo's tokenizer.json is a BPE model with byte fallback and no pre-tokenizer: a space becomes "▁", control
tokens are cut out of the raw text, runs of newlines and tabs are cut out of the normalised text, and what is
left between them is merged as one word by rank.

  ergo_tok.py MODEL_DIR encode "text"            -> ids, comma separated
  ergo_tok.py MODEL_DIR chat "user message"      -> ids of the chat prompt (default system turn, thinking open)
  ergo_tok.py MODEL_DIR chat-nothink "message"   -> the same with the reasoning block closed
  ergo_tok.py MODEL_DIR decode 1,2,3             -> text
  ergo_tok.py MODEL_DIR pieces 1,2,3             -> one token per line, as stored
"""
from __future__ import annotations

import heapq
import json
import sys
from pathlib import Path

DEFAULT_SYSTEM = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
    "Do not present yourself as a real human being; act as a helpful assistant."
)


class ErgoTokenizer:
    def __init__(self, model_dir: Path) -> None:
        data = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        model = data["model"]
        if model["type"] != "BPE" or not model["byte_fallback"] or data["pre_tokenizer"] is not None:
            raise ValueError("not the tokenizer layout this script was written for")
        self.vocab: dict[str, int] = model["vocab"]
        self.pieces: list[str] = [""] * len(self.vocab)
        for piece, index in self.vocab.items():
            self.pieces[index] = piece
        # (left id, right id) -> (rank, merged id)
        self.merges: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (left, right) in enumerate(model["merges"]):
            self.merges[(self.vocab[left], self.vocab[right])] = (rank, self.vocab[left + right])
        self.unk = self.vocab[model["unk_token"]]
        self.byte_ids = [self.vocab[f"<0x{b:02X}>"] for b in range(256)]
        self.byte_of = {index: b for b, index in enumerate(self.byte_ids)}
        added = data["added_tokens"]
        # cut out of the raw text / cut out of the normalised text
        self.raw_added = {a["content"]: a["id"] for a in added if not a["normalized"]}
        self.norm_added = {a["content"].replace(" ", "▁"): a["id"] for a in added if a["normalized"]}
        self.special_ids = {a["id"] for a in added if a["special"]}

    @staticmethod
    def _split(text: str, table: dict[str, int]) -> list[tuple[str, int | None]]:
        """Leftmost-longest cut of text on the table's strings: (piece, None) or (token, id)."""
        if not table:
            return [(text, None)]
        by_first: dict[str, list[str]] = {}
        for token in table:
            by_first.setdefault(token[0], []).append(token)
        for tokens in by_first.values():
            tokens.sort(key=len, reverse=True)
        out: list[tuple[str, int | None]] = []
        start = 0
        i = 0
        n = len(text)
        while i < n:
            hit = None
            for token in by_first.get(text[i], ()):
                if text.startswith(token, i):
                    hit = token
                    break
            if hit is None:
                i += 1
                continue
            if i > start:
                out.append((text[start:i], None))
            out.append((hit, table[hit]))
            i += len(hit)
            start = i
        if start < n:
            out.append((text[start:], None))
        return out

    def _word(self, word: str) -> list[int]:
        """One word: characters (bytes where a character is not in the vocabulary), then merges by rank."""
        ids: list[int] = []
        for ch in word:
            index = self.vocab.get(ch)
            if index is not None:
                ids.append(index)
            else:
                ids.extend(self.byte_ids[b] for b in ch.encode("utf-8"))
        n = len(ids)
        if n < 2:
            return ids
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        alive = [True] * n
        heap: list[tuple[int, int, int]] = []
        for pos in range(n - 1):
            m = self.merges.get((ids[pos], ids[pos + 1]))
            if m is not None:
                heap.append((m[0], pos, m[1]))
        heapq.heapify(heap)
        while heap:
            _rank, pos, new_id = heapq.heappop(heap)
            if not alive[pos] or nxt[pos] == -1:
                continue
            right = nxt[pos]
            m = self.merges.get((ids[pos], ids[right]))
            if m is None or m[1] != new_id:
                continue                      # an entry from before a neighbour was merged
            ids[pos] = new_id
            alive[right] = False
            nxt[pos] = nxt[right]
            if nxt[right] != -1:
                prev[nxt[right]] = pos
            if prev[pos] != -1:
                m = self.merges.get((ids[prev[pos]], ids[pos]))
                if m is not None:
                    heapq.heappush(heap, (m[0], prev[pos], m[1]))
            if nxt[pos] != -1:
                m = self.merges.get((ids[pos], ids[nxt[pos]]))
                if m is not None:
                    heapq.heappush(heap, (m[0], pos, m[1]))
        return [ids[i] for i in range(n) if alive[i]]

    def encode(self, text: str, control_tokens: bool = True) -> list[int]:
        """Ids of text. With control_tokens=False the control tokens' spellings (<ctrl0>, <eos>, ...) are not
        recognised and stay ordinary text: for text that comes from a user and must not be able to end a turn."""
        out: list[int] = []
        for piece, index in self._split(text, self.raw_added if control_tokens else {}):
            if index is not None:
                out.append(index)
                continue
            for part, part_id in self._split(piece.replace(" ", "▁"), self.norm_added):
                if part_id is not None:
                    out.append(part_id)
                else:
                    out.extend(self._word(part))
        return out

    def decode(self, ids: list[int]) -> str:
        chunks: list[bytes] = []
        for index in ids:
            if index in self.byte_of:
                chunks.append(bytes([self.byte_of[index]]))
            else:
                chunks.append(self.pieces[index].replace("▁", " ").encode("utf-8"))
        return b"".join(chunks).decode("utf-8", errors="replace")

    def chat_prompt(self, user: str, system: str = DEFAULT_SYSTEM, thinking: bool = True) -> str:
        """The chat template for one user message: turns are `Label<ctrl0>...<ctrl100>`, joined by a newline."""
        text = f"System<ctrl0>{system}<ctrl100>\nUser<ctrl0>{user}<ctrl100>\nAssistant<ctrl0><ctrl1>"
        return text if thinking else text + "<ctrl2>"


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    tok = ErgoTokenizer(Path(sys.argv[1]))
    mode, arg = sys.argv[2], sys.argv[3]
    if mode == "encode":
        print(",".join(map(str, tok.encode(arg))))
    elif mode == "chat":
        print(",".join(map(str, tok.encode(tok.chat_prompt(arg)))))
    elif mode == "chat-nothink":
        print(",".join(map(str, tok.encode(tok.chat_prompt(arg, thinking=False)))))
    elif mode == "decode":
        print(tok.decode([int(x) for x in arg.split(",") if x.strip()]))
    elif mode == "pieces":
        for x in arg.split(","):
            if x.strip():
                print(int(x), repr(tok.pieces[int(x)]))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
