#!/usr/bin/env python3
"""An OpenAI-style chat endpoint for Amazon Ergo, over one engine process that stays up (ds4-ergo --serve on a Mac,
ds4-ergo-cuda --serve on NVIDIA cards). Standard library only.

  ergo_server.py MODEL_DIR [--engine PATH] [--host 127.0.0.1] [--port 8091] [--ctx 8192]
                 [--mirror DIR]... [--engine-arg ARG]... [--max-tokens 512] [--request-timeout 3600]

  GET  /health                 the engine's state
  GET  /v1/models              the one model, "amazon-ergo"
  POST /v1/chat/completions    messages -> a reply; "stream": true sends it as it is generated (server-sent events)

What the endpoint does and does not do:
- Generation is greedy: temperature, top_p and seed are accepted and ignored.
- The model reasons before it answers. The reasoning is returned as `reasoning_content` beside `content` (in
  `delta` when streaming). `"enable_thinking": false` closes the reasoning block in the prompt.
- An assistant message may carry `reasoning_content`; sent back with the conversation, the engine recognises the
  earlier turns as what it has already computed and only reads the new ones. Without it the earlier reply is
  rendered with an empty reasoning block, as the model's chat template does, and computed again from there.
- Text in messages is literal: a control token's spelling in a message (<ctrl100> and the like) stays text.
- One request is served at a time; others wait their turn. Tools and images are refused.
- A reply that a client stops reading is still generated to its end (the engine has no way to stop early), and
  the next request waits for it.
"""
from __future__ import annotations

import argparse
import codecs
import json
import logging
import signal
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ergo_tok import DEFAULT_SYSTEM, ErgoTokenizer  # noqa: E402

LOG = logging.getLogger("ergo-server")
MODEL_NAME = "amazon-ergo"
LABELS = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant"}


class BadRequest(Exception):
    """The request cannot be served as it is; the text goes back to the client."""


class EngineError(Exception):
    """The engine refused a request or went away."""


class Engine:
    """The engine process and the one conversation with it. All access goes through `lock`."""

    def __init__(self, command: list[str]) -> None:
        self.command = command
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.started = 0.0
        self.requests = 0

    def start(self) -> None:
        LOG.info("starting the engine: %s", " ".join(self.command))
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.started = time.time()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()                      # the engine ends when its input does
            proc.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()

    def generate(self, ids: list[int], max_tokens: int) -> Iterator[int]:
        """The reply's ids as the engine writes them. The caller holds `lock` and must run this to its end."""
        if not self.alive():
            self.stop()
            self.start()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.requests += 1
        try:
            self.proc.stdin.write(f"gen {max_tokens} ids {','.join(map(str, ids))}\n")
            self.proc.stdin.flush()
        except OSError as e:
            self.stop()
            raise EngineError(f"the engine does not take requests: {e}") from e
        while True:
            line = self.proc.stdout.readline()
            if not line:
                code = self.proc.poll()
                self.stop()
                raise EngineError(f"the engine ended during a reply (exit status {code})")
            line = line.strip()
            if line == "end":
                return
            if line.startswith("error"):
                # the engine writes one line and waits for the next request: nothing to read up to "end"
                raise EngineError(line[len("error"):].strip() or "the engine refused the request")
            if line:
                yield int(line)


class Chat:
    """Messages to ids, and ids back to text, by the model's chat template."""

    def __init__(self, tok: ErgoTokenizer) -> None:
        self.tok = tok
        v = tok.vocab
        self.turn_open, self.think_open, self.think_close, self.turn_close = v["<ctrl0>"], v["<ctrl1>"], v["<ctrl2>"], v["<ctrl100>"]
        self.stops = {self.turn_close, v["<eos>"]}

    @staticmethod
    def text_of(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                else:
                    raise BadRequest("only text content is supported")
            return "".join(parts)
        raise BadRequest("a message's content is a string or a list of text parts")

    def render(self, messages: list[dict[str, Any]], thinking: bool) -> list[int]:
        """The conversation as ids, ending where the model's reply starts."""
        if not isinstance(messages, list) or not messages:
            raise BadRequest("messages must be a list with at least one message")
        if not any(isinstance(m, dict) and m.get("role") in ("system", "developer") for m in messages):
            messages = [{"role": "system", "content": DEFAULT_SYSTEM}, *messages]
        ids: list[int] = []
        for n, message in enumerate(messages):
            if not isinstance(message, dict):
                raise BadRequest("a message must be an object")
            role = message.get("role")
            if role not in LABELS:
                raise BadRequest(f"unsupported role: {role!r} (tools are not supported)")
            if message.get("tool_calls"):
                raise BadRequest("tool calls are not supported")
            ids += self.tok.encode(("\n" if n else "") + LABELS[role]) + [self.turn_open]
            if role == "assistant":
                ids += [self.think_open] + self.tok.encode(self.text_of(message.get("reasoning_content")), control_tokens=False)
                ids += [self.think_close]
            ids += self.tok.encode(self.text_of(message.get("content")), control_tokens=False) + [self.turn_close]
        ids += self.tok.encode("\nAssistant") + [self.turn_open, self.think_open]
        if not thinking:
            ids.append(self.think_close)
        return ids

    def piece(self, index: int) -> bytes:
        if index in self.tok.byte_of:
            return bytes([self.tok.byte_of[index]])
        return self.tok.pieces[index].replace("▁", " ").encode("utf-8")


def reply_parts(chat: Chat, ids: Iterator[int], thinking: bool) -> Iterator[tuple[str, str]]:
    """("reasoning" | "content" | "finish", text) as the reply comes; "finish" carries "stop" or "length" last."""
    part = "reasoning" if thinking else "content"
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    finish = "length"
    for index in ids:
        if index in chat.stops:
            finish = "stop"
            continue                                    # the engine ends the reply here; read on to its "end"
        if index == chat.think_close and part == "reasoning":
            rest = decoder.decode(b"", final=True)
            if rest:
                yield part, rest
            part, decoder = "content", codecs.getincrementaldecoder("utf-8")(errors="replace")
            continue
        text = decoder.decode(chat.piece(index))
        if text:
            yield part, text
    rest = decoder.decode(b"", final=True)
    if rest:
        yield part, rest
    yield "finish", finish


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ergo-server"
    engine: Engine
    chat: Chat
    ctx: int
    default_max_tokens: int
    request_timeout: float

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.info("%s %s", self.address_string(), fmt % args)

    def send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, status: HTTPStatus, message: str, kind: str) -> None:
        self.send_json(status, {"error": {"message": message, "type": kind}})

    def do_GET(self) -> None:                           # noqa: N802 (the base class's name)
        if self.path == "/health":
            self.send_json(HTTPStatus.OK, {"status": "ok", "engine_running": self.engine.alive(), "busy": self.engine.lock.locked(),
                                           "requests": self.engine.requests, "model": MODEL_NAME})
        elif self.path == "/v1/models":
            self.send_json(HTTPStatus.OK, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "amazon"}]})
        else:
            self.send_error_json(HTTPStatus.NOT_FOUND, "no such path", "not_found")

    def do_POST(self) -> None:                          # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error_json(HTTPStatus.NOT_FOUND, "no such path", "not_found")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 64 * 1024 * 1024:
                raise BadRequest("a JSON body with a Content-Length is required")
            try:
                body = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError) as e:
                raise BadRequest(f"the body is not JSON: {e}") from e
            if not isinstance(body, dict):
                raise BadRequest("the body must be a JSON object")
            if body.get("tools") or body.get("functions"):
                raise BadRequest("tools are not supported")
            thinking = bool(body.get("enable_thinking", True))
            max_tokens = body.get("max_completion_tokens", body.get("max_tokens", self.default_max_tokens))
            if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
                raise BadRequest("max_tokens must be a positive integer")
            ids = self.chat.render(body.get("messages"), thinking)
            if len(ids) + max_tokens > self.ctx:
                raise BadRequest(f"the conversation is {len(ids)} tokens and max_tokens {max_tokens}: more than the {self.ctx} positions the engine holds")
        except BadRequest as e:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(e), "invalid_request_error")
            return
        if not self.engine.lock.acquire(timeout=self.request_timeout):
            self.send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, "the engine is busy with earlier requests", "server_busy")
            return
        try:
            if body.get("stream"):
                self.reply_stream(ids, max_tokens, thinking)
            else:
                self.reply_whole(ids, max_tokens, thinking)
        finally:
            self.engine.lock.release()

    def reply_whole(self, ids: list[int], max_tokens: int, thinking: bool) -> None:
        t0 = time.time()
        text = {"reasoning": [], "content": []}
        finish, n = "length", 0
        try:
            counted = self.counted(self.engine.generate(ids, max_tokens))
            for part, piece in reply_parts(self.chat, counted, thinking):
                if part == "finish":
                    finish = piece
                else:
                    text[part].append(piece)
            n = self.generated
        except EngineError as e:
            LOG.error("engine: %s", e)
            self.send_error_json(HTTPStatus.BAD_GATEWAY, str(e), "engine_error")
            return
        self.note(len(ids), n, t0)
        message: dict[str, Any] = {"role": "assistant", "content": "".join(text["content"])}
        if thinking:
            message["reasoning_content"] = "".join(text["reasoning"])
        self.send_json(HTTPStatus.OK, {
            "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(t0), "model": MODEL_NAME,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}})

    def reply_stream(self, ids: list[int], max_tokens: int, thinking: bool) -> None:
        t0 = time.time()
        ident = "chatcmpl-" + uuid.uuid4().hex
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        listening = True

        def event(delta: dict[str, Any], finish: str | None = None, usage: dict[str, int] | None = None) -> None:
            nonlocal listening
            if not listening:
                return
            chunk: dict[str, Any] = {"id": ident, "object": "chat.completion.chunk", "created": int(t0), "model": MODEL_NAME,
                                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                chunk["usage"] = usage
            try:
                self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
            except OSError:
                listening = False                       # the client went away: the reply is still read to its end
                LOG.info("the client stopped listening; finishing the reply for the engine's sake")

        event({"role": "assistant"})
        try:
            counted = self.counted(self.engine.generate(ids, max_tokens))
            for part, piece in reply_parts(self.chat, counted, thinking):
                if part == "finish":
                    n = self.generated
                    event({}, piece, {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n})
                else:
                    event({"reasoning_content" if part == "reasoning" else "content": piece})
        except EngineError as e:
            LOG.error("engine: %s", e)
            if listening:
                try:
                    self.wfile.write(b"data: " + json.dumps({"error": {"message": str(e), "type": "engine_error"}}).encode("utf-8") + b"\n\n")
                except OSError:
                    pass
            return
        self.note(len(ids), self.generated, t0)
        if listening:
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

    def counted(self, ids: Iterator[int]) -> Iterator[int]:
        self.generated = 0
        for index in ids:
            self.generated += 1
            yield index

    def note(self, n_prompt: int, n_generated: int, t0: float) -> None:
        dt = time.time() - t0
        LOG.info("reply: %d prompt tokens, %d generated in %.1f s (%.2f tok/s overall)", n_prompt, n_generated, dt, n_generated / dt if dt > 0 else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--engine", default=str(Path(__file__).resolve().parents[2] / "ds4-ergo"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=8192, help="positions the engine holds: the conversation and the reply")
    ap.add_argument("--mirror", action="append", default=[], help="another copy of the shards on another drive")
    ap.add_argument("--engine-arg", action="append", default=[],
                    help="an argument passed on to the engine as it is; write --engine-arg=--tp for one that starts with a dash")
    ap.add_argument("--max-tokens", type=int, default=512, help="tokens to generate when a request does not say")
    ap.add_argument("--request-timeout", type=float, default=3600.0, help="seconds a request may wait for its turn")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    tok = ErgoTokenizer(Path(args.model_dir))
    command = [args.engine, args.model_dir]
    for directory in args.mirror:
        command += ["--mirror", directory]
    command += [*args.engine_arg, "--serve", "--ctx", str(args.ctx)]
    engine = Engine(command)
    engine.start()

    Handler.engine, Handler.chat, Handler.ctx = engine, Chat(tok), args.ctx
    Handler.default_max_tokens, Handler.request_timeout = args.max_tokens, args.request_timeout
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    def shut_down(signum: int, _frame: Any) -> None:
        LOG.info("signal %d: shutting down", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shut_down)
    signal.signal(signal.SIGTERM, shut_down)
    LOG.info("listening on http://%s:%d (model %s, %d positions)", args.host, args.port, MODEL_NAME, args.ctx)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        with engine.lock:
            engine.stop()
        LOG.info("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
