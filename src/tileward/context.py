"""Tileward Context in front of a model you serve yourself.

`ContextTransport` wraps the httpx transport an OpenAI-compatible client uses to reach your model.
On each chat completion that carries `X-Tileward-Conversation`, it asks Tileward Context for the
messages to send, forwards them to your model, and hands the model's answer back so later turns
can recall it. Every other request passes through. If Context cannot answer in time, the request
goes to your model as it was.

```python
import httpx
from openai import OpenAI
from tileward.context import ContextTransport

model = OpenAI(
    base_url="http://my-model:8000/v1",
    api_key="...",
    default_headers={"X-Tileward-Conversation": "ticket-20417"},
    http_client=httpx.Client(transport=ContextTransport()),  # key from TILEWARD_API_KEY
)
```
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Set

import httpx

from ._version import __version__
from .config import DEFAULT_BASE_URL

__all__ = ["ContextTransport", "AsyncContextTransport", "CONVERSATION_HEADER", "SAVED_HEADER"]

log = logging.getLogger("tileward.context")

CONVERSATION_HEADER = "X-Tileward-Conversation"
SAVED_HEADER = "X-Tileward-Context-Saved"
# Values of the conversation header that send a turn whole and keep it out of the thread.
OFF = ("off", "none", "0", "false", "no")

COMPRESS_TIMEOUT = 3.0
REPLY_TIMEOUT = 10.0

_USER_AGENT = f"tileward-python/{__version__} (context-transport)"
# Reasons a turn went whole that point at a problem rather than at the turn itself.
_WARN = frozenset(
    {"timeout", "unreachable", "context_error", "invalid_response", "context_unavailable",
     "allowance_spent", "insufficient_balance"}
)

OnCompress = Callable[[Dict[str, Any]], None]


def _is_chat(request: httpx.Request) -> bool:
    return request.method == "POST" and request.url.path.rstrip("/").endswith("/chat/completions")


def _upstream(
    request: httpx.Request, content: Optional[bytes] = None, *, identity: bool = False
) -> httpx.Request:
    """`request` as it goes to the model: without the conversation header, and with `content` as
    its body when given. `identity` asks for an unencoded answer, which is read for the reply."""
    drop = {CONVERSATION_HEADER.lower()}
    if content is not None:
        drop |= {"content-length", "transfer-encoding"}
    if identity:
        drop.add("accept-encoding")
    headers = [(k, v) for k, v in request.headers.multi_items() if k.lower() not in drop]
    if identity:
        headers.append(("Accept-Encoding", "identity"))
    if content is None:
        return httpx.Request(
            request.method, request.url, headers=headers, stream=request.stream,
            extensions=request.extensions,
        )
    return httpx.Request(
        request.method, request.url, headers=headers, content=content,
        extensions=request.extensions,
    )


def _object(raw: bytes) -> Optional[Dict[str, Any]]:
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def _answer(raw: bytes) -> Optional[str]:
    """The text of a chat completion's first choice, or None if `raw` is not one."""
    data = _object(raw)
    try:
        message = data["choices"][0]["message"]  # type: ignore[index]
    except (KeyError, IndexError, TypeError):
        return None
    return _text(message.get("content")) if isinstance(message, dict) else None


def _readable(response: httpx.Response, turn: _Turn, core: _Core) -> bool:
    """Whether the model's answer is one to store: a 2xx the transport can read."""
    if not 200 <= response.status_code < 300:
        return False
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        core._reply_failed(turn, "the answer came back encoded")
        return False
    return True


def _is_stream(response: httpx.Response) -> bool:
    return "text/event-stream" in response.headers.get("content-type", "")


class _Turn:
    """What Context said about one chat request."""

    def __init__(
        self,
        label: Optional[str],
        *,
        messages: Optional[List[Any]] = None,
        remember: bool = False,
        unwritten: Optional[List[Any]] = None,
        reason: Optional[str] = None,
        usage: Optional[Dict[str, Any]] = None,
        status: Optional[int] = None,
    ) -> None:
        self.label = label
        self.messages = messages
        self.remember = remember
        self.unwritten = unwritten or []
        self.info: Dict[str, Any] = {
            "conversation": label,
            "compressed": messages is not None,
            "reason": reason,
            "saved_tokens": None,
        }
        if usage:
            self.info.update(
                saved_tokens=usage.get("saved_tokens"),
                used_tokens=usage.get("used_tokens"),
                items=usage.get("items"),
            )
        if status is not None:
            self.info["status"] = status

    @property
    def saved(self) -> Optional[int]:
        value = self.info.get("saved_tokens")
        return value if isinstance(value, int) else None

    @classmethod
    def read(cls, label: str, response: httpx.Response) -> _Turn:
        if response.status_code != 200:
            return cls(label, reason="context_error", status=response.status_code)
        data = _object(response.content)
        ext = data.get("tileward") if data else None
        if not data or not isinstance(data.get("messages"), list) or not isinstance(ext, dict):
            return cls(label, reason="invalid_response")
        unwritten = ext.get("unwritten")
        unwritten = unwritten if isinstance(unwritten, list) else []
        remember = ext.get("remember_reply") is True
        if ext.get("compressed") is True:
            usage = ext.get("context_compression")
            return cls(
                label, messages=data["messages"], remember=remember, unwritten=unwritten,
                usage=usage if isinstance(usage, dict) else None,
            )
        return cls(label, remember=remember, unwritten=unwritten, reason=ext.get("reason"))


class _StreamText:
    """Collects the answer's text from a chat-completions event stream as its bytes pass."""

    def __init__(self) -> None:
        self._buf = b""
        self._parts: List[str] = []
        self.finished = False
        self.failed = False

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk
        while True:
            end = self._buf.find(b"\n")
            if end < 0:
                return
            line, self._buf = self._buf[:end], self._buf[end + 1 :]
            self._line(line.strip())

    def end(self) -> None:
        self._line(self._buf.strip())
        self._buf = b""

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.finished = True
            return
        event = _object(data)
        if event is None:
            return
        if "error" in event:
            self.failed = True
            return
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                self._parts.append(delta["content"])
            if choice.get("finish_reason"):
                self.finished = True


class _ReplyAtEnd(httpx.SyncByteStream):
    """Passes the model's stream through untouched and replies once it has finished. A stream that
    errors or is cut before its end is not replied to."""

    def __init__(self, stream: httpx.SyncByteStream, done: Callable[[str], None]) -> None:
        self._stream = stream
        self._done = done
        self._text = _StreamText()
        self._sent = False

    def __iter__(self) -> Iterator[bytes]:
        try:
            for chunk in self._stream:
                self._text.feed(chunk)
                yield chunk
        except Exception:
            self._text.failed = True
            raise
        self._text.end()
        self._finish()

    def close(self) -> None:
        try:
            self._stream.close()
        finally:
            self._finish()

    def _finish(self) -> None:
        if self._sent or self._text.failed or not self._text.finished:
            return
        self._sent = True
        self._done(self._text.text)


class _AsyncReplyAtEnd(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, done: Callable[[str], None]) -> None:
        self._stream = stream
        self._done = done
        self._text = _StreamText()
        self._sent = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._stream:
                self._text.feed(chunk)
                yield chunk
        except Exception:
            self._text.failed = True
            raise
        self._text.end()
        self._finish()

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            self._finish()

    def _finish(self) -> None:
        if self._sent or self._text.failed or not self._text.finished:
            return
        self._sent = True
        self._done(self._text.text)


class _Core:
    def __init__(
        self,
        *,
        tileward_key: Optional[str],
        base_url: Optional[str],
        timeout: float,
        reply_timeout: float,
        on_compress: Optional[OnCompress],
    ) -> None:
        key = tileward_key or os.environ.get("TILEWARD_API_KEY", "").strip()
        if not key:
            raise ValueError("No Tileward API key: pass tileward_key= or set TILEWARD_API_KEY.")
        self._key = key
        root = (base_url or os.environ.get("TILEWARD_BASE_URL", "").strip() or DEFAULT_BASE_URL)
        root = root.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        self._compress_url = f"{root}/v1/context/compress"
        self._reply_url = f"{root}/v1/context/reply"
        self._timeout = timeout
        self._reply_timeout = reply_timeout
        self._on_compress = on_compress

    def _headers(self, label: str) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._key}",
            CONVERSATION_HEADER: label,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }

    @staticmethod
    def _compress_body(payload: Dict[str, Any]) -> bytes:
        body: Dict[str, Any] = {"messages": payload["messages"]}
        if payload.get("tools"):
            body["tools"] = payload["tools"]
        return json.dumps(body, ensure_ascii=False).encode()

    @staticmethod
    def _rewritten(payload: Dict[str, Any], messages: List[Any]) -> bytes:
        return json.dumps({**payload, "messages": messages}, ensure_ascii=False).encode()

    def _report(self, turn: _Turn) -> None:
        info = turn.info
        if info["compressed"]:
            log.info("conversation %s: compressed, %s tokens saved", turn.label, turn.saved)
        else:
            level = logging.WARNING if info["reason"] in _WARN else logging.INFO
            detail = f" ({info['status']})" if "status" in info else ""
            log.log(level, "conversation %s: sent whole: %s%s", turn.label, info["reason"], detail)
        if self._on_compress is not None:
            try:
                self._on_compress(dict(info))
            except Exception:
                log.exception("on_compress raised; ignored")

    def _plan(self, request: httpx.Request) -> Optional[str]:
        """The conversation label of a chat request, or None when there is none."""
        label = request.headers.get(CONVERSATION_HEADER, "").strip()
        if label:
            return label
        self._report(_Turn(None, reason="no_conversation"))
        return None

    def _reply_body(self, turn: _Turn, text: str) -> bytes:
        body = {"content": text, "unwritten": turn.unwritten}
        return json.dumps(body, ensure_ascii=False).encode()

    def _reply_failed(self, turn: _Turn, what: str) -> None:
        log.warning("conversation %s: reply not stored: %s", turn.label, what)

    @staticmethod
    def _headers_out(response: httpx.Response, turn: _Turn) -> httpx.Headers:
        headers = httpx.Headers(response.headers)
        if turn.saved is not None:
            headers[SAVED_HEADER] = str(turn.saved)
        return headers


class ContextTransport(httpx.BaseTransport):
    """An httpx transport that runs each chat completion through Tileward Context.

    `transport` is how requests reach your model (a plain `httpx.HTTPTransport()` by default).
    The Tileward key goes only to Tileward and your model's credentials only to your model.

    `on_compress(info)` is called once per chat completion with what Context did: `conversation`,
    `compressed`, `reason` (why a turn went whole), `saved_tokens`, and `used_tokens` and `items`
    when it compressed.
    """

    def __init__(
        self,
        transport: Optional[httpx.BaseTransport] = None,
        *,
        tileward_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = COMPRESS_TIMEOUT,
        reply_timeout: float = REPLY_TIMEOUT,
        on_compress: Optional[OnCompress] = None,
        tileward_client: Optional[httpx.Client] = None,
    ) -> None:
        self._core = _Core(
            tileward_key=tileward_key, base_url=base_url, timeout=timeout,
            reply_timeout=reply_timeout, on_compress=on_compress,
        )
        self._transport = transport or httpx.HTTPTransport()
        self._owns_client = tileward_client is None
        self._tileward = tileward_client or httpx.Client()
        self._lock = threading.Lock()
        self._pending: Dict[str, threading.Thread] = {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        core = self._core
        if not _is_chat(request):
            if CONVERSATION_HEADER in request.headers:
                request = _upstream(request)
            return self._transport.handle_request(request)
        label = core._plan(request)
        if label is None:
            return self._transport.handle_request(request)
        body = request.read()
        payload = _object(body)
        if label.lower() in OFF:
            turn = _Turn(label, reason="off")
        elif payload is None or not isinstance(payload.get("messages"), list):
            turn = _Turn(label, reason="unreadable_request")
        else:
            self._wait_for_reply(label)
            turn = self._compress(label, payload)
        core._report(turn)
        content = body if turn.messages is None else core._rewritten(payload or {}, turn.messages)
        response = self._transport.handle_request(
            _upstream(request, content, identity=turn.remember)
        )
        return self._respond(response, turn)

    def _compress(self, label: str, payload: Dict[str, Any]) -> _Turn:
        core = self._core
        try:
            response = self._tileward.post(
                core._compress_url, headers=core._headers(label),
                content=core._compress_body(payload), timeout=core._timeout,
            )
        except httpx.TimeoutException:
            return _Turn(label, reason="timeout")
        except httpx.HTTPError:
            return _Turn(label, reason="unreachable")
        return _Turn.read(label, response)

    def _respond(self, response: httpx.Response, turn: _Turn) -> httpx.Response:
        headers = self._core._headers_out(response, turn)
        stream: httpx.SyncByteStream = response.stream  # type: ignore[assignment]
        if turn.remember and _readable(response, turn, self._core):
            if _is_stream(response):
                stream = _ReplyAtEnd(stream, lambda text: self._reply_later(turn, text))
            else:
                try:
                    raw = b"".join(stream)
                finally:
                    stream.close()
                text = _answer(raw)
                if text is None:
                    self._core._reply_failed(turn, "the answer was not a chat completion")
                else:
                    self._reply_later(turn, text)
                stream = httpx.ByteStream(raw)
        return httpx.Response(
            response.status_code, headers=headers, stream=stream, extensions=response.extensions
        )

    def _reply_later(self, turn: _Turn, text: str) -> None:
        """Store the answer off the caller's path. The next turn of the same conversation waits
        for it, so the thread is written in order."""
        label = turn.label or ""

        def run() -> None:
            try:
                self._reply(turn, text)
            finally:
                with self._lock:
                    if self._pending.get(label) is threading.current_thread():
                        del self._pending[label]

        thread = threading.Thread(target=run, name=f"tileward-reply-{label}")
        with self._lock:
            self._pending[label] = thread
        thread.start()

    def _reply(self, turn: _Turn, text: str) -> None:
        core = self._core
        try:
            response = self._tileward.post(
                core._reply_url, headers=core._headers(turn.label or ""),
                content=core._reply_body(turn, text), timeout=core._reply_timeout,
            )
        except Exception as exc:
            core._reply_failed(turn, type(exc).__name__)
            return
        if response.status_code >= 300:
            core._reply_failed(turn, f"HTTP {response.status_code}")

    def _wait_for_reply(self, label: str) -> None:
        with self._lock:
            thread = self._pending.get(label)
        if thread is not None:
            thread.join(self._core._reply_timeout)

    def close(self) -> None:
        with self._lock:
            pending = list(self._pending.values())
        for thread in pending:
            thread.join(self._core._reply_timeout)
        self._transport.close()
        if self._owns_client:
            self._tileward.close()


class AsyncContextTransport(httpx.AsyncBaseTransport):
    """`ContextTransport` for `httpx.AsyncClient`. Close the client (or use it as an async context
    manager) so replies still in flight are stored before the program exits."""

    def __init__(
        self,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        *,
        tileward_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = COMPRESS_TIMEOUT,
        reply_timeout: float = REPLY_TIMEOUT,
        on_compress: Optional[OnCompress] = None,
        tileward_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._core = _Core(
            tileward_key=tileward_key, base_url=base_url, timeout=timeout,
            reply_timeout=reply_timeout, on_compress=on_compress,
        )
        self._transport = transport or httpx.AsyncHTTPTransport()
        self._owns_client = tileward_client is None
        self._tileward = tileward_client or httpx.AsyncClient()
        self._pending: Dict[str, asyncio.Task] = {}
        self._tasks: Set[asyncio.Task] = set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        core = self._core
        if not _is_chat(request):
            if CONVERSATION_HEADER in request.headers:
                request = _upstream(request)
            return await self._transport.handle_async_request(request)
        label = core._plan(request)
        if label is None:
            return await self._transport.handle_async_request(request)
        body = await request.aread()
        payload = _object(body)
        if label.lower() in OFF:
            turn = _Turn(label, reason="off")
        elif payload is None or not isinstance(payload.get("messages"), list):
            turn = _Turn(label, reason="unreadable_request")
        else:
            await self._wait_for_reply(label)
            turn = await self._compress(label, payload)
        core._report(turn)
        content = body if turn.messages is None else core._rewritten(payload or {}, turn.messages)
        response = await self._transport.handle_async_request(
            _upstream(request, content, identity=turn.remember)
        )
        return await self._respond(response, turn)

    async def _compress(self, label: str, payload: Dict[str, Any]) -> _Turn:
        core = self._core
        try:
            response = await self._tileward.post(
                core._compress_url, headers=core._headers(label),
                content=core._compress_body(payload), timeout=core._timeout,
            )
        except httpx.TimeoutException:
            return _Turn(label, reason="timeout")
        except httpx.HTTPError:
            return _Turn(label, reason="unreachable")
        return _Turn.read(label, response)

    async def _respond(self, response: httpx.Response, turn: _Turn) -> httpx.Response:
        headers = self._core._headers_out(response, turn)
        stream: httpx.AsyncByteStream = response.stream  # type: ignore[assignment]
        if turn.remember and _readable(response, turn, self._core):
            if _is_stream(response):
                stream = _AsyncReplyAtEnd(stream, lambda text: self._reply_later(turn, text))
            else:
                try:
                    raw = b"".join([chunk async for chunk in stream])
                finally:
                    await stream.aclose()
                text = _answer(raw)
                if text is None:
                    self._core._reply_failed(turn, "the answer was not a chat completion")
                else:
                    self._reply_later(turn, text)
                stream = httpx.ByteStream(raw)
        return httpx.Response(
            response.status_code, headers=headers, stream=stream, extensions=response.extensions
        )

    def _reply_later(self, turn: _Turn, text: str) -> None:
        label = turn.label or ""
        task = asyncio.ensure_future(self._reply(turn, text))
        self._pending[label] = task
        self._tasks.add(task)

        def done(t: asyncio.Task) -> None:
            self._tasks.discard(t)
            if self._pending.get(label) is t:
                del self._pending[label]

        task.add_done_callback(done)

    async def _reply(self, turn: _Turn, text: str) -> None:
        core = self._core
        try:
            response = await self._tileward.post(
                core._reply_url, headers=core._headers(turn.label or ""),
                content=core._reply_body(turn, text), timeout=core._reply_timeout,
            )
        except Exception as exc:
            core._reply_failed(turn, type(exc).__name__)
            return
        if response.status_code >= 300:
            core._reply_failed(turn, f"HTTP {response.status_code}")

    async def _wait_for_reply(self, label: str) -> None:
        task = self._pending.get(label)
        if task is not None:
            await asyncio.wait({task}, timeout=self._core._reply_timeout)

    async def aclose(self) -> None:
        if self._tasks:
            await asyncio.wait(set(self._tasks), timeout=self._core._reply_timeout)
        await self._transport.aclose()
        if self._owns_client:
            await self._tileward.aclose()
