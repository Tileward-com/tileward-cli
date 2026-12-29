"""`twcli context proxy`: the same transport, served over HTTP in front of a model."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import pytest
from click.testing import CliRunner

from tileward.cli.agents import proxy as agents_proxy
from tileward.cli.context_proxy import ContextProxy
from tileward.cli.main import cli
from tileward.context import ContextTransport

TW_KEY = "tw_live_contextkey"
MODEL_KEY = "sk-model-only"
CONV = {"X-Tileward-Conversation": "ticket-20417"}
TRANSCRIPT = [
    {"role": "system", "content": "You are the support desk."},
    {"role": "user", "content": "The VPN drops every hour."},
    {"role": "assistant", "content": "Which client version?"},
    {"role": "user", "content": "4.2, since the update."},
]
SHORTER = [TRANSCRIPT[0], TRANSCRIPT[-1]]
UNWRITTEN = [{"role": "user", "text": "4.2, since the update."}]
ANSWER = "Roll back to 4.1."

Seen = Tuple[str, str, Dict[str, str], bytes]


def event(text: Optional[str] = None, finish: Optional[str] = None) -> bytes:
    delta = {"content": text} if text is not None else {}
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


def send_json(h: BaseHTTPRequestHandler, status: int, payload: Any, **headers: str) -> None:
    body = json.dumps(payload).encode()
    h.send_response(status)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(body)))
    for key, value in headers.items():
        h.send_header(key.replace("_", "-"), value)
    h.end_headers()
    h.wfile.write(body)


class Stub:
    """A real HTTP server on a loopback port, recording each request it gets."""

    def __init__(self, answer: Callable[[BaseHTTPRequestHandler, bytes], None]) -> None:
        self.requests: List[Seen] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _any(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                headers = {k.lower(): v for k, v in self.headers.items()}
                stub.requests.append((self.command, self.path, headers, body))
                answer(self, body)

            do_GET = do_POST = _any

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def bodies(self, path: str) -> List[Dict[str, Any]]:
        return [json.loads(body) for _, p, _, body in self.requests if p == path]


def model_answer(h: BaseHTTPRequestHandler, body: bytes) -> None:
    if h.path.startswith("/v1/models"):
        send_json(h, 200, {"data": [{"id": "my-model"}], "path": h.path})
        return
    if json.loads(body).get("stream"):
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Connection", "close")
        h.end_headers()
        for i, piece in enumerate(["Roll ", "back ", "to 4.1."]):
            if i:
                time.sleep(0.4)
            h.wfile.write(event(piece))
            h.wfile.flush()
        h.wfile.write(event(finish="stop") + b"data: [DONE]\n\n")
        return
    message = {"role": "assistant", "content": ANSWER}
    send_json(h, 200, {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})


def context_answer(delay: float = 0.0) -> Callable[[BaseHTTPRequestHandler, bytes], None]:
    def answer(h: BaseHTTPRequestHandler, body: bytes) -> None:
        if h.path == "/v1/context/reply":
            h.send_response(204)
            h.end_headers()
            return
        time.sleep(delay)
        ext = {"compressed": True, "remember_reply": True, "unwritten": UNWRITTEN,
               "context_compression": {"used_tokens": 10, "saved_tokens": 90, "items": 2}}
        send_json(h, 200, {"messages": SHORTER, "tileward": ext}, X_Tileward_Context_Saved="90")

    return answer


@pytest.fixture
def model():
    stub = Stub(model_answer)
    yield stub
    stub.close()


@pytest.fixture
def context():
    stub = Stub(context_answer())
    yield stub
    stub.close()


def serve(model: Stub, context_url: str, **kw: Any) -> ContextProxy:
    transport = ContextTransport(tileward_key=TW_KEY, base_url=context_url, **kw)
    proxy = ContextProxy(upstream=f"{model.url}/v1", transport=transport, port=0)
    proxy.start()
    return proxy


def caller(proxy: ContextProxy) -> httpx.Client:
    return httpx.Client(base_url=proxy.base_url, headers={"Authorization": f"Bearer {MODEL_KEY}"})


def test_a_chat_turn_through_the_proxy(model, context):
    proxy = serve(model, context.url)
    try:
        with caller(proxy) as c:
            response = c.post(
                "/chat/completions", json={"model": "my-model", "messages": TRANSCRIPT},
                headers=CONV,
            )
    finally:
        proxy.stop()
    assert response.json()["choices"][0]["message"]["content"] == ANSWER
    assert response.headers["x-tileward-context-saved"] == "90"
    method, path, headers, body = model.requests[0]
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert json.loads(body) == {"model": "my-model", "messages": SHORTER}
    assert headers["authorization"] == f"Bearer {MODEL_KEY}"
    assert "x-tileward-conversation" not in headers
    assert TW_KEY not in json.dumps(headers)
    for _, _, headers, _ in context.requests:
        assert headers["authorization"] == f"Bearer {TW_KEY}"
        assert headers["x-tileward-conversation"] == "ticket-20417"
    assert context.bodies("/v1/context/reply") == [{"content": ANSWER, "unwritten": UNWRITTEN}]


def test_a_streamed_answer_arrives_as_it_is_generated_and_is_stored_once(model, context):
    proxy = serve(model, context.url)
    try:
        with caller(proxy) as c:
            started = time.monotonic()
            body = {"model": "my-model", "messages": TRANSCRIPT, "stream": True}
            with c.stream("POST", "/chat/completions", json=body, headers=CONV) as response:
                chunks = response.iter_raw()
                assert b"Roll " in next(chunks)
                first = time.monotonic() - started
                rest = b"".join(chunks)
            total = time.monotonic() - started
    finally:
        proxy.stop()
    assert first < 0.35 and total > 0.75
    assert rest.endswith(b"data: [DONE]\n\n")
    assert context.bodies("/v1/context/reply") == [
        {"content": "Roll back to 4.1.", "unwritten": UNWRITTEN}
    ]


def test_other_routes_pass_through_untouched(model, context):
    proxy = serve(model, context.url)
    try:
        with caller(proxy) as c:
            listed = c.get("/models?limit=5", headers=CONV).json()
    finally:
        proxy.stop()
    assert listed == {"data": [{"id": "my-model"}], "path": "/v1/models?limit=5"}
    assert "x-tileward-conversation" not in model.requests[0][2]
    assert context.requests == []


def test_health_is_answered_here_and_paths_outside_v1_are_not_found(model, context):
    proxy = serve(model, context.url)
    try:
        assert httpx.get(proxy.base_url.replace("/v1", "/healthz")).json() == {"ok": True}
        missing = httpx.get(proxy.base_url.replace("/v1", "/admin"))
    finally:
        proxy.stop()
    assert missing.status_code == 404
    assert model.requests == []


def test_a_model_that_does_not_answer_is_a_502(context):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
    transport = ContextTransport(tileward_key=TW_KEY, base_url=context.url)
    proxy = ContextProxy(
        upstream=f"http://127.0.0.1:{closed_port}/v1", transport=transport, port=0
    )
    proxy.start()
    try:
        response = httpx.post(
            f"{proxy.base_url}/chat/completions", json={"messages": TRANSCRIPT}, headers=CONV
        )
    finally:
        proxy.stop()
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"


def test_a_slow_context_costs_no_more_than_its_timeout(model):
    slow = Stub(context_answer(delay=2.0))
    proxy = serve(model, slow.url, timeout=0.3)
    try:
        with caller(proxy) as c:
            started = time.monotonic()
            response = c.post(
                "/chat/completions", json={"model": "my-model", "messages": TRANSCRIPT},
                headers=CONV,
            )
            elapsed = time.monotonic() - started
    finally:
        proxy.stop()
        slow.close()
    assert response.json()["choices"][0]["message"]["content"] == ANSWER
    assert elapsed < 1.5
    assert json.loads(model.requests[0][3])["messages"] == TRANSCRIPT


def test_the_command_serves_with_this_profile_key_and_api_host(model, context, monkeypatch):
    seen: Dict[str, Any] = {}

    def run_once(server: ContextProxy, on_ready: Callable[[], None], **_: Any) -> None:
        server.start()
        on_ready()
        try:
            seen["response"] = httpx.post(
                f"{server.base_url}/chat/completions",
                json={"model": "my-model", "messages": TRANSCRIPT},
                headers={**CONV, "Authorization": f"Bearer {MODEL_KEY}"},
            )
        finally:
            server.stop()

    monkeypatch.setattr(agents_proxy, "run_until_stopped", run_once)
    result = CliRunner().invoke(
        cli,
        ["context", "proxy", "--upstream", f"{model.url}/v1", "--listen", "127.0.0.1:0"],
        env={"TILEWARD_API_KEY": TW_KEY, "TILEWARD_BASE_URL": context.url},
    )
    assert result.exit_code == 0, result.output
    assert "serving http://127.0.0.1:" in result.output
    assert seen["response"].json()["choices"][0]["message"]["content"] == ANSWER
    assert context.requests[0][2]["authorization"] == f"Bearer {TW_KEY}"
    assert json.loads(model.requests[0][3])["messages"] == SHORTER


@pytest.mark.parametrize(
    "args, message",
    [
        (["--upstream", "model:8000/v1"], "http:// or https://"),
        (["--upstream", "http://m/v1", "--listen", "8088"], "HOST:PORT"),
        (["--upstream", "http://m/v1", "--listen", "127.0.0.1:99999"], "HOST:PORT"),
    ],
)
def test_the_command_refuses_a_bad_address(args, message):
    result = CliRunner().invoke(
        cli, ["context", "proxy", *args], env={"TILEWARD_API_KEY": TW_KEY}
    )
    assert result.exit_code == 2
    assert message in result.output


def test_the_command_needs_a_key():
    result = CliRunner().invoke(cli, ["context", "proxy", "--upstream", "http://m/v1"])
    assert result.exit_code == 1
    assert "No API key" in result.output
