"""A fake local model server for the tests (package D1 plan, 16.11.2026): a ThreadingHTTPServer on 127.0.0.1 with
a free port, a list of scenarios per path, and a record of every request."""

import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@dataclass
class Reply:
    """One scenario: a JSON body (or raw bytes) with a status, after an optional delay; or a dropped connection."""
    body: object = None
    status: int = 200
    raw: bytes | None = None
    delay: float = 0.0
    drop: bool = False
    headers: dict[str, str] = field(default_factory=dict)


def chat_body(content: str = '{"answer": "x"}', eval_count: int | None = 10, prompt_eval_count: int | None = 100,
              done: bool = True, done_reason: str = "stop") -> dict:
    body = {"model": "m", "message": {"role": "assistant", "content": content}, "done": done,
            "done_reason": done_reason}
    if eval_count is not None:
        body["eval_count"] = eval_count
    if prompt_eval_count is not None:
        body["prompt_eval_count"] = prompt_eval_count
    return body


@dataclass
class FakeServer:
    scenarios: dict[str, list[Reply]] = field(default_factory=dict)
    requests: list[tuple[str, str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                fake._serve(self, None)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                fake._serve(self, json.loads(raw) if raw else None)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        # A short poll interval: shutdown() waits for it, in every test.
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01},
                                        daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def on(self, path: str, *replies: Reply) -> "FakeServer":
        self.scenarios[path] = list(replies)
        return self

    def paths(self) -> list[str]:
        return [path for _, path, _ in self.requests]

    def bodies(self, path: str) -> list[object]:
        return [body for _, p, body in self.requests if p == path]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _serve(self, handler: BaseHTTPRequestHandler, body: object) -> None:
        self.requests.append((handler.command, handler.path, body))
        queue = self.scenarios.get(handler.path) or [Reply({"error": "not found"}, 404)]
        # The last scenario of a path repeats.
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if reply.delay:
            time.sleep(reply.delay)
        if reply.drop:
            handler.close_connection = True
            handler.connection.close()
            return
        data = reply.raw if reply.raw is not None else json.dumps(reply.body).encode()
        try:
            handler.send_response(reply.status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(data)))
            for name, value in reply.headers.items():
                handler.send_header(name, value)
            handler.end_headers()
            handler.wfile.write(data)
        except OSError:
            # The client gave up first (a timeout test).
            pass


@pytest.fixture
def fake() -> Iterator[FakeServer]:
    server = FakeServer()
    yield server
    server.close()
