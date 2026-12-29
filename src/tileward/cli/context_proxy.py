"""The proxy `twcli context proxy` runs: OpenAI-compatible, in front of a model you serve.

Every `/v1/*` request is forwarded to the upstream model through `ContextTransport`, so chat
completions that carry `X-Tileward-Conversation` go through Tileward Context and everything else
passes through. The caller's own `Authorization` goes to the model; the Tileward key stays here.
"""

from __future__ import annotations

import json
import logging
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler
from typing import Any, Dict, Optional

import httpx
import voluptuous as vol

from .._http import STREAM_TIMEOUT
from ..context import ContextTransport
from .agents.proxy import _CLIENT_GONE, _CONTENT_LENGTH, _MAX_BODY_BYTES, _Server

log = logging.getLogger("tileward.context.proxy")

_HOP_BY_HOP = frozenset(
    {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
     "transfer-encoding", "upgrade", "host", "content-length"}
)


class _ProxyServer(_Server):
    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if exc is not None and not isinstance(exc, _CLIENT_GONE):
            log.error("request failed", exc_info=exc)


class _ProxyServer6(_ProxyServer):
    address_family = socket.AF_INET6


def _error(message: str, kind: str) -> Dict[str, Any]:
    return {"error": {"message": message, "type": kind}}


def _make_handler(transport: ContextTransport, upstream: str, timeout: httpx.Timeout) -> Any:
    class Handler(BaseHTTPRequestHandler):
        server_version = "twcli-context-proxy"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib's signature
            log.debug("%s %s", self.address_string(), format % args)

        def _json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if self.command != "HEAD":
                    self.wfile.write(body)
            except _CLIENT_GONE:
                self.close_connection = True

        def _body(self) -> Optional[bytes]:
            if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                self._json(411, _error("Send a Content-Length.", "invalid_request_error"))
                return None
            try:
                length = _CONTENT_LENGTH(self.headers.get("Content-Length", "0"))
            except vol.Invalid:
                self._json(400, _error("Content-Length is not a number.", "invalid_request_error"))
                return None
            if length > _MAX_BODY_BYTES:
                self._json(413, _error("Request body too large.", "invalid_request_error"))
                return None
            return self.rfile.read(length) if length else b""

        def _forward(self) -> None:
            path = self.path
            if path == "/healthz":
                self._json(200, {"ok": True})
                return
            if not (path == "/v1" or path.startswith(("/v1/", "/v1?"))):
                self._json(404, _error(f"No route {path}: this proxy serves /v1.", "not_found"))
                return
            body = self._body()
            if body is None:
                return
            headers = [(k, v) for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP]
            request = httpx.Request(
                self.command, upstream + path[len("/v1"):], headers=headers, content=body,
                extensions={"timeout": timeout.as_dict()},
            )
            try:
                response = transport.handle_request(request)
            except httpx.HTTPError as exc:
                log.warning("%s %s: the model did not answer: %s", self.command, path,
                            type(exc).__name__)
                self._json(502, _error(
                    f"The model at {upstream} did not answer ({type(exc).__name__}).",
                    "upstream_error",
                ))
                return
            stream: httpx.SyncByteStream = response.stream  # type: ignore[assignment]
            try:
                self.send_response_only(response.status_code)
                self.log_request(response.status_code)
                for key, value in response.headers.multi_items():
                    if key.lower() not in ("connection", "keep-alive", "transfer-encoding"):
                        self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if self.command != "HEAD":
                    for chunk in stream:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except _CLIENT_GONE:
                pass
            except httpx.HTTPError as exc:
                log.warning("%s %s: the model's answer broke off: %s", self.command, path,
                            type(exc).__name__)
            finally:
                stream.close()

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _forward

    return Handler


class ContextProxy:
    """Construct, `.start()`, read `.base_url`, `.stop()` when done. Stopping waits for answers
    still being stored, then closes `transport`."""

    def __init__(
        self,
        *,
        upstream: str,
        transport: ContextTransport,
        host: str = "127.0.0.1",
        port: int = 8088,
        timeout: float = STREAM_TIMEOUT,
    ) -> None:
        self.upstream = upstream.rstrip("/")
        self._transport = transport
        handler = _make_handler(transport, self.upstream, httpx.Timeout(timeout, connect=10.0))
        server = _ProxyServer6 if ":" in host else _ProxyServer
        self._httpd = server((host, port), handler)
        self._thread: Optional[threading.Thread] = None

    @property
    def host(self) -> str:
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host = self.host
        return f"http://{'[' + host + ']' if ':' in host else host}:{self.port}/v1"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._transport.close()
