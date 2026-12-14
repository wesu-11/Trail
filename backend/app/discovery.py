from __future__ import annotations

import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime

import httpx

from app.errors import AppError, UpstreamError, UpstreamTimeoutError
from app.interfaces import DiscoveryPaper

logger = logging.getLogger("trail.discovery")

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"

DEFAULT_USER_AGENT = "Trail/0.1 (academic research assistant)"
_ACCEPT = "application/atom+xml"
# Statuses worth retrying: rate limiting and transient server-side failures.
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
# arXiv asks for at most one request every three seconds over a single
# connection (https://info.arxiv.org/help/api/tou.html).  Retries and
# Retry-After waits are floored at this interval; requests are never issued
# faster, even across separate calls on the same provider.
MIN_REQUEST_INTERVAL_SECONDS = 3.0

_VERSION_RE = re.compile(r"v\d+$")


class RateLimitError(AppError):
    status_code = 429
    code = "rate_limited"
    message = "The upstream arXiv API rate limit was reached."


def normalize_external_id(raw: str) -> str:
    value = raw.strip()
    if not value:
        return ""
    value = value.split("?", 1)[0].split("#", 1)[0]
    for marker in ("/abs/", "/pdf/"):
        index = value.find(marker)
        if index != -1:
            value = value[index + len(marker) :]
            break
    if value.lower().endswith(".pdf"):
        value = value[:-4]
    value = value.strip("/")
    value = _VERSION_RE.sub("", value)
    return value.strip("/")


def _text(element: ET.Element, path: str) -> str | None:
    found = element.find(path)
    if found is None or found.text is None:
        return None
    return " ".join(found.text.split())


def _parse_entry(entry: ET.Element) -> DiscoveryPaper:
    raw_id = _text(entry, f"{ATOM}id") or ""
    external_id = normalize_external_id(raw_id)
    title = _text(entry, f"{ATOM}title") or ""
    abstract = _text(entry, f"{ATOM}summary")
    published_text = _text(entry, f"{ATOM}published")
    published: date | None = None
    if published_text:
        try:
            published = date.fromisoformat(published_text[:10])
        except ValueError:
            published = None

    authors = [
        name
        for author in entry.findall(f"{ATOM}author")
        if (name := _text(author, f"{ATOM}name"))
    ]

    url = f"https://arxiv.org/abs/{external_id}" if external_id else ""
    pdf_url: str | None = None
    for link in entry.findall(f"{ATOM}link"):
        href = link.get("href")
        if not href:
            continue
        if link.get("title") == "pdf" or "/pdf/" in href:
            pdf_url = href
        if link.get("rel") == "alternate":
            url = href

    categories: list[str] = []
    primary = entry.find(f"{ARXIV}primary_category")
    if primary is not None and primary.get("term"):
        categories.append(primary.get("term", ""))
    for category in entry.findall(f"{ATOM}category"):
        term = category.get("term")
        if term and term not in categories:
            categories.append(term)

    return DiscoveryPaper(
        external_id=external_id,
        title=title,
        authors=authors,
        url=url,
        source="arxiv",
        published=published,
        abstract=abstract,
        pdf_url=pdf_url,
        categories=categories,
        doi=_text(entry, f"{ARXIV}doi"),
        venue=_text(entry, f"{ARXIV}journal_ref"),
    )


def parse_feed(content: bytes) -> list[DiscoveryPaper]:
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise UpstreamError(
            "The arXiv response was not a valid Atom feed.",
            code="arxiv_invalid_response",
            details={"cause": str(exc)},
        ) from exc
    return [_parse_entry(entry) for entry in root.findall(f"{ATOM}entry")]


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header (seconds or HTTP date)."""

    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


class ArxivDiscoveryProvider:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 15.0,
        connect_timeout_seconds: float = 5.0,
        total_timeout_seconds: float | None = None,
        max_retries: int = 2,
        client: httpx.Client | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        backoff_base_seconds: float = 1.0,
        backoff_max_seconds: float = 8.0,
        min_request_interval_seconds: float = MIN_REQUEST_INTERVAL_SECONDS,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.connect_timeout_seconds = connect_timeout_seconds
        # Hard cap for one logical request, retries and backoff included.  The
        # default leaves room for all attempts at the per-attempt timeout.
        self.total_timeout_seconds = (
            total_timeout_seconds
            if total_timeout_seconds is not None
            else timeout_seconds * (max_retries + 1) + backoff_max_seconds
        )
        self.max_retries = max_retries
        self.user_agent = user_agent
        self.backoff_base_seconds = backoff_base_seconds
        self.backoff_max_seconds = backoff_max_seconds
        self.min_request_interval_seconds = max(0.0, min_request_interval_seconds)
        self._last_request_at: float | None = None
        self._sleep = sleep or time.sleep
        self._client = client
        self._owned_client: httpx.Client | None = None

    # -- client lifecycle -------------------------------------------------
    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        if self._owned_client is None:
            self._owned_client = httpx.Client(
                follow_redirects=True,
                # arXiv asks for a single connection at a time.
                limits=httpx.Limits(
                    max_keepalive_connections=1,
                    max_connections=1,
                ),
            )
        return self._owned_client

    def close(self) -> None:
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def __enter__(self) -> ArxivDiscoveryProvider:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- request handling -------------------------------------------------
    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            self.timeout_seconds,
            connect=min(self.connect_timeout_seconds, self.timeout_seconds),
            write=min(10.0, self.timeout_seconds),
            pool=min(5.0, self.timeout_seconds),
        )

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self.user_agent, "Accept": _ACCEPT}

    def _backoff_seconds(self, attempt: int) -> float:
        base = self.backoff_base_seconds * (2**attempt)
        return min(base, self.backoff_max_seconds) + random.uniform(0.0, 0.5)

    def _remaining(self, deadline: float) -> float:
        return deadline - time.monotonic()

    def _attempt_timeout(self, deadline: float) -> httpx.Timeout:
        remaining = max(0.001, self._remaining(deadline))
        read = min(self.timeout_seconds, remaining)
        return httpx.Timeout(
            read,
            connect=min(self.connect_timeout_seconds, read),
            write=min(10.0, read),
            pool=min(5.0, read),
        )

    def _policy_delay(self) -> float:
        """Seconds to wait so consecutive requests respect arXiv's policy."""

        if self._last_request_at is None:
            return 0.0
        elapsed = time.monotonic() - self._last_request_at
        return max(0.0, self.min_request_interval_seconds - elapsed)

    def _request(self, params: dict[str, str]) -> bytes:
        attempts = max(1, self.max_retries + 1)
        client = self._get_client()
        deadline = time.monotonic() + self.total_timeout_seconds
        # The classification of the *latest* outcome wins: an earlier timeout
        # must not mask a later rate limit or server error (and vice versa).
        last_timeout: Exception | None = None
        last_error: Exception | None = None
        last_status: int | None = None
        delay = 0.0

        for attempt in range(attempts):
            # Space requests: at least the policy interval since the previous
            # one, and at least the retry backoff / Retry-After when retrying.
            delay = max(delay, self._policy_delay())
            if delay > 0:
                remaining = self._remaining(deadline)
                if remaining <= 0:
                    break
                self._sleep(min(delay, remaining))
                delay = 0.0
            if self._remaining(deadline) <= 0:
                break

            self._last_request_at = time.monotonic()
            try:
                response = client.get(
                    self.base_url,
                    params=params,
                    headers=self._headers(),
                    timeout=self._attempt_timeout(deadline),
                )
            except httpx.TimeoutException as exc:
                last_timeout = exc
                last_status = None
                last_error = None
                delay = self._backoff_seconds(attempt)
                logger.warning(
                    "arXiv request timed out (attempt %d/%d, %.1fs): %s",
                    attempt + 1,
                    attempts,
                    self.timeout_seconds,
                    exc,
                )
            except httpx.HTTPError as exc:
                last_error = exc
                last_status = None
                delay = self._backoff_seconds(attempt)
                logger.warning(
                    "arXiv request failed (attempt %d/%d): %s: %s",
                    attempt + 1,
                    attempts,
                    type(exc).__name__,
                    exc,
                )
            else:
                if response.status_code == 200:
                    return response.content
                retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
                if response.status_code in _RETRYABLE_STATUSES:
                    last_status = response.status_code
                    last_timeout = None
                    last_error = None
                    delay = max(retry_after or 0.0, self._backoff_seconds(attempt))
                    logger.warning(
                        "arXiv returned %d (attempt %d/%d, retry_after=%s)",
                        response.status_code,
                        attempt + 1,
                        attempts,
                        retry_after,
                    )
                else:
                    logger.error(
                        "arXiv rejected the request with %d for %s",
                        response.status_code,
                        self.base_url,
                    )
                    raise UpstreamError(
                        "arXiv request failed.",
                        details={"status": response.status_code},
                    )

        if last_timeout is not None:
            raise UpstreamTimeoutError(
                "arXiv request timed out.",
                details={
                    "attempts": attempts,
                    "timeout_seconds": self.timeout_seconds,
                    "total_timeout_seconds": self.total_timeout_seconds,
                    "cause": str(last_timeout),
                },
            )
        if last_status == 429:
            raise RateLimitError(
                details={"attempts": attempts, "base_url": self.base_url}
            )
        if last_status is not None:
            raise UpstreamError(
                "arXiv request failed.",
                details={"status": last_status, "attempts": attempts},
            )
        raise UpstreamError(
            "arXiv request failed.",
            details={
                "cause": str(last_error) if last_error else "",
                "attempts": attempts,
            },
        )

    # -- public API -------------------------------------------------------
    def search(self, query: str, limit: int, offset: int) -> list[DiscoveryPaper]:
        cleaned = " ".join(query.split())
        params = {
            "search_query": f"all:{cleaned}",
            "start": str(offset),
            "max_results": str(limit),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        return parse_feed(self._request(params))

    def get_paper(self, external_id: str) -> DiscoveryPaper | None:
        params = {"id_list": normalize_external_id(external_id)}
        papers = parse_feed(self._request(params))
        return papers[0] if papers else None
