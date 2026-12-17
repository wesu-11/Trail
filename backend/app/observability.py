"""Low-overhead request correlation and access logging.

One ASGI middleware assigns (or accepts a caller-supplied) ``X-Request-ID``,
exposes it through a context variable for log lines, echoes it in the
response, and emits exactly one access line with status and duration.  It
never logs request bodies, query strings, prompts or session tokens.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextvars import ContextVar

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("trail.access")

_REQUEST_ID: ContextVar[str] = ContextVar("trail_request_id", default="-")
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def current_request_id() -> str:
    """Correlation id of the in-flight request (``-`` outside a request)."""

    return _REQUEST_ID.get()


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp, api_prefix: str = "") -> None:
        self.app = app
        self.api_prefix = api_prefix.rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        supplied = ""
        for name, value in scope.get("headers") or []:
            if name == b"x-request-id":
                supplied = value.decode("latin-1")
                break
        request_id = (
            supplied if _SAFE_REQUEST_ID.match(supplied) else uuid.uuid4().hex[:16]
        )
        token = _REQUEST_ID.set(request_id)
        started = time.perf_counter()
        status = 0
        error: str | None = None

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                headers = list(message.get("headers") or [])
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            route = scope.get("route")
            route_path = getattr(route, "path", None) or scope.get("path", "")
            # APIRoute.path is the template without the router prefix; add it
            # back so the access line names the real endpoint.
            if (
                self.api_prefix
                and route_path.startswith("/")
                and not route_path.startswith(f"{self.api_prefix}/")
            ):
                route_path = f"{self.api_prefix}{route_path}"
            level = (
                logging.ERROR
                if status >= 500 or error
                else logging.WARNING
                if status >= 400
                else logging.INFO
            )
            logger.log(
                level,
                "request_completed request_id=%s method=%s route=%s status=%s "
                "duration_ms=%.3f error=%s",
                request_id,
                scope.get("method"),
                route_path,
                status or "-",
                duration_ms,
                error or "-",
            )
            _REQUEST_ID.reset(token)


__all__ = ["RequestIdMiddleware", "current_request_id"]
