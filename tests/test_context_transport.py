"""ContextTransport: chat completions through Tileward Context on their way to your own model."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
import pytest

from tileward.context import AsyncContextTransport, ContextTransport

TW_KEY = "tw_live_contextkey"
MODEL_KEY = "sk-model-only"
MODEL = "http://model.test/v1"
TILEWARD = "https://api.test"
CONV = {"X-Tileward-Conversation": "ticket-20417"}

TRANSCRIPT = [
    {"role": "system", "content": "You are the support desk."},
    {"role": "user", "content": "The VPN drops every hour."},
    {"role": "assistant", "content": "Which client version?"},
    {"role": "user", "content": "4.2, since the update."},
]
SHORTER = [
    {"role": "system", "content": "You are the support desk.\n\nEarlier: the VPN drops hourly."},
    {"role": "user", "content": "4.2, since the update."},
]
UNWRITTEN = [{"role": "user", "text": "4.2, since the update."}]
ANSWER = "Roll back to 4.1."


def chat_body(**extra: Any) -> Dict[str, Any]:
    return {"model": "my-model", "messages": TRANSCRIPT, "temperature": 0.2, "max_tokens": 300,
            **extra}


class FakeContext:
    """Tileward's compress and reply routes, recording every call."""

    def __init__(self, mode: str = "compress") -> None:
        self.mode = mode
        self.calls: List[httpx.Request] = []
        self.reply_delay = 0.0
        self.reply_status = 204
        self.lock = threading.Lock()

    # A reply is recorded when it has been stored, not when it arrives: the order that matters is
    # the order the thread was written in.
    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/context/reply":
            if self.reply_delay:
                time.sleep(self.reply_delay)
            with self.lock:
                self.calls.append(request)
            return httpx.Response(self.reply_status)
        with self.lock:
            self.calls.append(request)
        return self.compress(request)

    async def handle_async(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/context/reply":
            if self.reply_delay:
                await asyncio.sleep(self.reply_delay)
            self.calls.append(request)
            return httpx.Response(self.reply_status)
        self.calls.append(request)
        return self.compress(request)

    def compress(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/context/compress"
        if self.mode == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if self.mode == "refused":
            raise httpx.ConnectError("refused", request=request)
        if self.mode == "5xx":
            return httpx.Response(503, json={"error": {"message": "down"}})
        if self.mode == "garbage":
            return httpx.Response(200, text="<html>maintenance</html>")
        body = json.loads(request.content)
        if body.get("tools"):
            ext = {"compressed": False, "remember_reply": False, "unwritten": [], "reason": "tools"}
            return httpx.Response(200, json={"messages": body["messages"], "tileward": ext})
        if self.mode == "whole":
            ext = {"compressed": False, "remember_reply": True, "unwritten": UNWRITTEN,
                   "reason": "short_history"}
            return httpx.Response(200, json={"messages": body["messages"], "tileward": ext})
        ext = {"compressed": True, "remember_reply": True, "unwritten": UNWRITTEN,
               "context_compression": {"used_tokens": 10, "saved_tokens": 90, "items": 2}}
        return httpx.Response(
            200, json={"messages": SHORTER, "tileward": ext},
            headers={"X-Tileward-Context-Saved": "90"},
        )

    def paths(self) -> List[str]:
        return [c.url.path.rsplit("/", 1)[-1] for c in self.calls]

    def compresses(self) -> List[Dict[str, Any]]:
        return [json.loads(c.content) for c in self.calls if c.url.path.endswith("/compress")]

    def replies(self) -> List[Dict[str, Any]]:
        return [json.loads(c.content) for c in self.calls if c.url.path.endswith("/reply")]


def event(text: Optional[str] = None, finish: Optional[str] = None) -> bytes:
    delta = {"content": text} if text is not None else {}
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


class Events(httpx.SyncByteStream):
    def __init__(self, pieces: List[str], gap: float = 0.0, fail_at: Optional[int] = None,
                 finish: bool = True) -> None:
        self.pieces, self.gap, self.fail_at, self.finish = pieces, gap, fail_at, finish
        self.closed = False

    def __iter__(self):
        for i, piece in enumerate(self.pieces):
            if i == self.fail_at:
                raise httpx.RemoteProtocolError("peer closed connection")
            if i and self.gap:
                time.sleep(self.gap)
            yield event(piece)
        if self.finish:
            yield event(finish="stop")
            yield b"data: [DONE]\n\n"

    def close(self) -> None:
        self.closed = True


class AsyncEvents(httpx.AsyncByteStream):
    def __init__(self, pieces: List[str], gap: float = 0.0) -> None:
        self.pieces, self.gap = pieces, gap

    async def __aiter__(self):
        for i, piece in enumerate(self.pieces):
            if i and self.gap:
                await asyncio.sleep(self.gap)
            yield event(piece)
        yield event(finish="stop")
        yield b"data: [DONE]\n\n"


def wants_stream(content: bytes) -> bool:
    try:
        return bool(json.loads(content).get("stream"))
    except (ValueError, AttributeError):
        return False


class FakeModel:
    """An OpenAI-compatible model server, recording every request it receives."""

    def __init__(self, status: int = 200, stream: Optional[httpx.SyncByteStream] = None) -> None:
        self.status = status
        self.stream = stream
        self.requests: List[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        return self.answer(request)

    async def handle_async(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        if wants_stream(request.content):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                stream=AsyncEvents(["Roll back ", "to 4.1."], gap=0.2),
            )
        return self.answer(request)

    def answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "my-model"}]})
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"echo": request.content.decode()})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "overloaded"}})
        if wants_stream(request.content):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                stream=self.stream or Events(["Roll back ", "to 4.1."]),
            )
        message = {"role": "assistant", "content": ANSWER}
        return httpx.Response(
            200, json={"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
        )

    def body(self, i: int = -1) -> Dict[str, Any]:
        return json.loads(self.requests[i].content)


def transport(context: FakeContext, model: FakeModel, **kw: Any) -> ContextTransport:
    return ContextTransport(
        httpx.MockTransport(model), tileward_key=TW_KEY, base_url=TILEWARD,
        tileward_client=httpx.Client(transport=httpx.MockTransport(context)), **kw,
    )


def client(t: httpx.BaseTransport) -> httpx.Client:
    return httpx.Client(
        transport=t, base_url=MODEL, headers={"Authorization": f"Bearer {MODEL_KEY}"}
    )


def turn(context: FakeContext, model: FakeModel, headers: Dict[str, str] = CONV,
         body: Optional[Dict[str, Any]] = None, **kw: Any) -> httpx.Response:
    with client(transport(context, model, **kw)) as c:
        return c.post("/chat/completions", json=body or chat_body(), headers=headers)


# -- the request the model gets


def test_the_model_gets_the_shorter_transcript_and_every_other_field_as_sent():
    context, model = FakeContext(), FakeModel()
    turn(context, model)
    sent = model.body()
    assert sent.pop("messages") == SHORTER
    expected = chat_body()
    expected.pop("messages")
    assert sent == expected
    assert context.compresses() == [{"messages": TRANSCRIPT}]


def test_the_conversation_header_never_reaches_the_model():
    context, model = FakeContext(), FakeModel()
    with client(transport(context, model)) as c:
        c.post("/chat/completions", json=chat_body(), headers=CONV)
        c.post("/chat/completions", json=chat_body(), headers={"X-Tileward-Conversation": "off"})
        c.get("/models", headers=CONV)
        c.post("/embeddings", json={"input": "x"}, headers=CONV)
    assert len(model.requests) == 4
    for request in model.requests:
        assert "x-tileward-conversation" not in request.headers


def test_without_the_header_the_request_reaches_the_model_untouched():
    context, model = FakeContext(), FakeModel()
    with client(transport(context, model)) as c:
        sent = c.build_request("POST", "/chat/completions", json=chat_body())
        c.send(sent)
    assert model.requests[0] is sent
    assert context.calls == []


@pytest.mark.parametrize("value", ["off", "OFF", "none", "0", "false", "no"])
def test_off_sends_the_turn_whole_and_calls_nothing(value):
    context, model, seen = FakeContext(), FakeModel(), []
    with client(transport(context, model, on_compress=seen.append)) as c:
        sent = c.build_request(
            "POST", "/chat/completions", json=chat_body(),
            headers={"X-Tileward-Conversation": value},
        )
        c.send(sent)
    assert model.requests[0].content == sent.content
    assert context.calls == []
    assert seen[0]["reason"] == "off"


def test_each_key_goes_only_to_its_own_host():
    context, model = FakeContext(), FakeModel()
    turn(context, model)
    turn(context, model, body=chat_body(stream=True)).read()
    assert model.requests and context.calls
    for request in model.requests:
        assert request.headers["authorization"] == f"Bearer {MODEL_KEY}"
        assert TW_KEY not in str(request.headers.raw) + request.content.decode()
        assert request.url.host == "model.test"
    for request in context.calls:
        assert request.headers["authorization"] == f"Bearer {TW_KEY}"
        assert MODEL_KEY not in str(request.headers.raw) + request.content.decode()
        assert request.url.host == "api.test"


def test_only_the_messages_and_tools_leave_for_context():
    context, model = FakeContext(), FakeModel()
    turn(context, model, body=chat_body(user="u-17", metadata={"team": "noc"}))
    assert context.compresses() == [{"messages": TRANSCRIPT}]


# -- fail open


@pytest.mark.parametrize(
    "mode, reason",
    [("timeout", "timeout"), ("refused", "unreachable"), ("5xx", "context_error"),
     ("garbage", "invalid_response")],
)
def test_when_context_fails_the_model_gets_the_request_as_it_was(mode, reason):
    context, model, seen = FakeContext(mode), FakeModel(), []
    response = turn(context, model, on_compress=seen.append)
    assert model.body()["messages"] == TRANSCRIPT
    assert response.json()["choices"][0]["message"]["content"] == ANSWER
    assert context.paths() == ["compress"]
    assert seen[0]["compressed"] is False and seen[0]["reason"] == reason
    assert "x-tileward-context-saved" not in response.headers


def test_a_request_that_is_not_json_goes_whole():
    context, model, seen = FakeContext(), FakeModel(), []
    with client(transport(context, model, on_compress=seen.append)) as c:
        c.post("/chat/completions", content=b"not json", headers=CONV)
    assert model.requests[0].content == b"not json"
    assert context.calls == []
    assert seen[0]["reason"] == "unreadable_request"


def test_a_failed_reply_is_logged_and_the_answer_still_arrives(caplog):
    context, model = FakeContext(), FakeModel()
    context.reply_status = 500
    with caplog.at_level(logging.WARNING, logger="tileward.context"):
        response = turn(context, model)
    assert response.json()["choices"][0]["message"]["content"] == ANSWER
    assert "reply not stored: HTTP 500" in caplog.text


def test_a_reply_that_cannot_connect_is_logged_not_raised(caplog):
    context, model = FakeContext(), FakeModel()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/reply"):
            raise httpx.ConnectError("refused", request=request)
        return context(request)

    t = ContextTransport(
        httpx.MockTransport(model), tileward_key=TW_KEY, base_url=TILEWARD,
        tileward_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with caplog.at_level(logging.WARNING, logger="tileward.context"), client(t) as c:
        response = c.post("/chat/completions", json=chat_body(), headers=CONV)
    assert response.status_code == 200
    assert "reply not stored: ConnectError" in caplog.text


# -- the reply


def test_the_answer_is_stored_once_with_what_was_unwritten():
    context, model = FakeContext(), FakeModel()
    turn(context, model)
    assert context.paths() == ["compress", "reply"]
    assert context.replies() == [{"content": ANSWER, "unwritten": UNWRITTEN}]


def test_a_turn_sent_whole_is_still_written():
    context, model, seen = FakeContext("whole"), FakeModel(), []
    turn(context, model, on_compress=seen.append)
    assert model.body()["messages"] == TRANSCRIPT
    assert context.replies() == [{"content": ANSWER, "unwritten": UNWRITTEN}]
    assert seen[0]["reason"] == "short_history"


def test_a_model_error_is_passed_back_and_not_stored():
    context, model = FakeContext(), FakeModel(status=503)
    response = turn(context, model)
    assert response.status_code == 503
    assert context.paths() == ["compress"]


def test_an_encoded_answer_is_passed_back_and_not_stored(caplog):
    context = FakeContext()

    def gzip_model(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-encoding": "gzip"}, content=b"\x1f\x8b")

    t = ContextTransport(
        httpx.MockTransport(gzip_model), tileward_key=TW_KEY, base_url=TILEWARD,
        tileward_client=httpx.Client(transport=httpx.MockTransport(context)),
    )
    with caplog.at_level(logging.WARNING, logger="tileward.context"):
        response = t.handle_request(httpx.Request(
            "POST", f"{MODEL}/chat/completions", json=chat_body(), headers=CONV
        ))
        t.close()
    assert response.headers["content-encoding"] == "gzip"
    assert context.paths() == ["compress"]
    assert "came back encoded" in caplog.text


def test_the_next_turn_waits_for_the_previous_answer_to_be_stored():
    context, model = FakeContext(), FakeModel()
    context.reply_delay = 0.3
    with client(transport(context, model)) as c:
        c.post("/chat/completions", json=chat_body(), headers=CONV)
        c.post("/chat/completions", json=chat_body(), headers=CONV)
    assert context.paths() == ["compress", "reply", "compress", "reply"]


def test_the_caller_does_not_wait_for_the_answer_to_be_stored():
    context, model = FakeContext(), FakeModel()
    context.reply_delay = 0.5
    with client(transport(context, model)) as c:
        started = time.monotonic()
        c.post("/chat/completions", json=chat_body(), headers=CONV)
        assert time.monotonic() - started < 0.4
    assert context.paths() == ["compress", "reply"]


# -- streaming


def test_streamed_chunks_reach_the_caller_as_they_arrive_and_are_stored_at_the_end():
    context = FakeContext()
    model = FakeModel(stream=Events(["Roll ", "back ", "to 4.1."], gap=0.4))
    with client(transport(context, model)) as c:
        started = time.monotonic()
        with c.stream("POST", "/chat/completions", json=chat_body(stream=True),
                      headers=CONV) as response:
            chunks = response.iter_raw()
            first = next(chunks)
            assert time.monotonic() - started < 0.3
            assert b"Roll " in first
            rest = list(chunks)
            assert context.paths() in (["compress"], ["compress", "reply"])
        assert time.monotonic() - started > 0.8
        assert b"[DONE]" in rest[-1]
    assert context.replies() == [{"content": "Roll back to 4.1.", "unwritten": UNWRITTEN}]


def test_a_stream_that_errors_is_not_stored():
    context = FakeContext()
    model = FakeModel(stream=Events(["Roll ", "back "], fail_at=1))
    with client(transport(context, model)) as c:
        with pytest.raises(httpx.RemoteProtocolError):
            with c.stream("POST", "/chat/completions", json=chat_body(stream=True),
                          headers=CONV) as response:
                response.read()
    assert context.paths() == ["compress"]


def test_a_stream_that_breaks_after_its_last_token_is_not_stored():
    context = FakeContext()

    class BreaksBeforeDone(Events):
        def __iter__(self):
            yield event("Roll back to 4.1.")
            yield event(finish="stop")
            raise httpx.RemoteProtocolError("peer closed connection")

    model = FakeModel(stream=BreaksBeforeDone([]))
    with client(transport(context, model)) as c:
        with pytest.raises(httpx.RemoteProtocolError):
            c.post("/chat/completions", json=chat_body(stream=True), headers=CONV)
    assert context.paths() == ["compress"]


def test_a_stream_the_caller_abandons_is_not_stored():
    context = FakeContext()
    events = Events(["Roll ", "back ", "to 4.1."])
    model = FakeModel(stream=events)
    with client(transport(context, model)) as c:
        with c.stream("POST", "/chat/completions", json=chat_body(stream=True),
                      headers=CONV) as response:
            next(response.iter_raw())
    assert events.closed
    assert context.paths() == ["compress"]


def test_a_stream_that_stops_before_its_end_is_not_stored():
    context = FakeContext()
    model = FakeModel(stream=Events(["Roll ", "back "], finish=False))
    with client(transport(context, model)) as c:
        c.post("/chat/completions", json=chat_body(stream=True), headers=CONV)
    assert context.paths() == ["compress"]


def test_a_stream_that_reports_an_error_event_is_not_stored():
    context = FakeContext()

    class ErrorEvent(Events):
        def __iter__(self):
            yield event("Roll ")
            yield b'data: {"error": {"message": "engine died"}}\n\n'
            yield b"data: [DONE]\n\n"

    model = FakeModel(stream=ErrorEvent([]))
    with client(transport(context, model)) as c:
        c.post("/chat/completions", json=chat_body(stream=True), headers=CONV)
    assert context.paths() == ["compress"]


def test_events_split_across_chunks_are_read_whole():
    context = FakeContext()
    whole = event("Roll back ") + event("to 4.1.") + event(finish="stop") + b"data: [DONE]"

    class Split(Events):
        def __iter__(self):
            for i in range(0, len(whole), 7):
                yield whole[i : i + 7]

    model = FakeModel(stream=Split([]))
    with client(transport(context, model)) as c:
        c.post("/chat/completions", json=chat_body(stream=True), headers=CONV)
    assert context.replies() == [{"content": "Roll back to 4.1.", "unwritten": UNWRITTEN}]


# -- what the caller sees


def test_the_saving_is_reported_on_the_response_only_when_compressed():
    assert turn(FakeContext(), FakeModel()).headers["x-tileward-context-saved"] == "90"
    assert "x-tileward-context-saved" not in turn(FakeContext("whole"), FakeModel()).headers


def test_on_compress_reports_each_turn_and_cannot_break_it():
    seen: List[Dict[str, Any]] = []

    def record(info: Dict[str, Any]) -> None:
        seen.append(info)
        raise RuntimeError("metrics backend down")

    response = turn(FakeContext(), FakeModel(), on_compress=record)
    assert response.status_code == 200
    assert seen == [{"conversation": "ticket-20417", "compressed": True, "reason": None,
                     "saved_tokens": 90, "used_tokens": 10, "items": 2}]
    seen.clear()
    turn(FakeContext(), FakeModel(), headers={}, on_compress=record)
    assert seen[0]["reason"] == "no_conversation"


def test_tools_pass_compress_answer_through_and_add_nothing():
    context, model = FakeContext(), FakeModel()
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    turn(context, model, body=chat_body(tools=tools))
    assert context.compresses() == [{"messages": TRANSCRIPT, "tools": tools}]
    assert model.body() == chat_body(tools=tools)
    assert context.paths() == ["compress"]


def test_other_requests_pass_through():
    context, model = FakeContext(), FakeModel()
    with client(transport(context, model)) as c:
        assert c.get("/models").json() == {"data": [{"id": "my-model"}]}
        echoed = c.post("/embeddings", json={"input": "x"}, headers=CONV).json()
    assert json.loads(echoed["echo"]) == {"input": "x"}
    assert context.calls == []


# -- construction


def test_the_key_is_required(monkeypatch):
    with pytest.raises(ValueError, match="TILEWARD_API_KEY"):
        ContextTransport(httpx.MockTransport(FakeModel()))
    monkeypatch.setenv("TILEWARD_API_KEY", TW_KEY)
    ContextTransport(httpx.MockTransport(FakeModel())).close()


@pytest.mark.parametrize("base", ["https://api.test", "https://api.test/", "https://api.test/v1"])
def test_the_api_host_may_be_given_with_or_without_v1(base):
    context = FakeContext()
    t = ContextTransport(
        httpx.MockTransport(FakeModel()), tileward_key=TW_KEY, base_url=base,
        tileward_client=httpx.Client(transport=httpx.MockTransport(context)),
    )
    with client(t) as c:
        c.post("/chat/completions", json=chat_body(), headers=CONV)
    assert [str(r.url) for r in context.calls] == [
        "https://api.test/v1/context/compress", "https://api.test/v1/context/reply",
    ]


# -- async


def async_transport(context: FakeContext, model: FakeModel, **kw: Any) -> AsyncContextTransport:
    return AsyncContextTransport(
        httpx.MockTransport(model.handle_async), tileward_key=TW_KEY, base_url=TILEWARD,
        tileward_client=httpx.AsyncClient(transport=httpx.MockTransport(context.handle_async)),
        **kw,
    )


def async_client(t: httpx.AsyncBaseTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=t, base_url=MODEL, headers={"Authorization": f"Bearer {MODEL_KEY}"}
    )


async def test_async_rewrites_forwards_and_stores():
    context, model = FakeContext(), FakeModel()
    async with async_client(async_transport(context, model)) as c:
        response = await c.post("/chat/completions", json=chat_body(), headers=CONV)
    assert response.headers["x-tileward-context-saved"] == "90"
    assert model.body()["messages"] == SHORTER
    assert "x-tileward-conversation" not in model.requests[0].headers
    assert context.replies() == [{"content": ANSWER, "unwritten": UNWRITTEN}]


async def test_async_streams_as_chunks_arrive_and_stores_once_at_the_end():
    context, model = FakeContext(), FakeModel()
    async with async_client(async_transport(context, model)) as c:
        started = time.monotonic()
        async with c.stream("POST", "/chat/completions", json=chat_body(stream=True),
                            headers=CONV) as response:
            chunks = response.aiter_raw()
            await chunks.__anext__()
            assert time.monotonic() - started < 0.15
            async for _ in chunks:
                pass
    assert context.replies() == [{"content": "Roll back to 4.1.", "unwritten": UNWRITTEN}]


@pytest.mark.parametrize("mode", ["timeout", "refused", "5xx"])
async def test_async_fails_open(mode):
    context, model = FakeContext(mode), FakeModel()
    async with async_client(async_transport(context, model)) as c:
        response = await c.post("/chat/completions", json=chat_body(), headers=CONV)
    assert response.json()["choices"][0]["message"]["content"] == ANSWER
    assert model.body()["messages"] == TRANSCRIPT
    assert context.paths() == ["compress"]


async def test_async_next_turn_waits_for_the_previous_answer_to_be_stored():
    context, model = FakeContext(), FakeModel()
    context.reply_delay = 0.2
    async with async_client(async_transport(context, model)) as c:
        await c.post("/chat/completions", json=chat_body(), headers=CONV)
        await c.post("/chat/completions", json=chat_body(), headers=CONV)
    assert context.paths() == ["compress", "reply", "compress", "reply"]


async def test_async_off_and_missing_header_call_nothing():
    context, model = FakeContext(), FakeModel()
    async with async_client(async_transport(context, model)) as c:
        await c.post("/chat/completions", json=chat_body())
        await c.post("/chat/completions", json=chat_body(),
                     headers={"X-Tileward-Conversation": "off"})
    assert context.calls == []
    assert all(model.body(i)["messages"] == TRANSCRIPT for i in (0, 1))


# -- the OpenAI SDK, when it is installed


def test_the_openai_sdk_through_the_transport():
    openai = pytest.importorskip("openai")
    context, model = FakeContext(), FakeModel()
    sdk = openai.OpenAI(
        base_url=MODEL, api_key=MODEL_KEY, default_headers=CONV, max_retries=0,
        http_client=httpx.Client(transport=transport(context, model)),
    )
    reply = sdk.chat.completions.create(model="my-model", messages=TRANSCRIPT)
    assert reply.choices[0].message.content == ANSWER
    streamed = "".join(
        chunk.choices[0].delta.content or ""
        for chunk in sdk.chat.completions.create(model="my-model", messages=TRANSCRIPT, stream=True)
        if chunk.choices
    )
    sdk.close()
    assert streamed == "Roll back to 4.1."
    assert [r["content"] for r in context.replies()] == [ANSWER, "Roll back to 4.1."]
    for request in model.requests:
        assert json.loads(request.content)["messages"] == SHORTER
        assert "x-tileward-conversation" not in request.headers
        assert request.headers["authorization"] == f"Bearer {MODEL_KEY}"
