"""arXiv metadata lookup.

Only used to resolve the PDF URL (and fill missing metadata) for a selected paper;
discovery itself lives in the backend.  The arXiv API needs no key, but it is rate
limited, so requests use a timeout, bounded retries and backoff.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from rag.ingestion.contracts import IngestionError

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
_VERSION_RE = re.compile(r"v\d+$")


@dataclass(slots=True)
class ArxivMetadata:
    external_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str | None = None
    published: str | None = None
    url: str = ""
    pdf_url: str | None = None
    categories: list[str] = field(default_factory=list)
    doi: str | None = None
    venue: str | None = None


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
    return _VERSION_RE.sub("", value).strip("/")


def _text(element: ET.Element, path: str) -> str | None:
    found = element.find(path)
    if found is None or found.text is None:
        return None
    return " ".join(found.text.split())


def parse_arxiv_feed(content: bytes) -> list[ArxivMetadata]:
    root = ET.fromstring(content)
    papers: list[ArxivMetadata] = []
    for entry in root.findall(f"{ATOM}entry"):
        external_id = normalize_external_id(_text(entry, f"{ATOM}id") or "")
        pdf_url: str | None = None
        url = f"https://arxiv.org/abs/{external_id}" if external_id else ""
        for link in entry.findall(f"{ATOM}link"):
            href = link.get("href")
            if not href:
                continue
            if link.get("title") == "pdf" or "/pdf/" in href:
                pdf_url = href
            if link.get("rel") == "alternate":
                url = href
        categories: list[str] = []
        for category in entry.findall(f"{ATOM}category"):
            term = category.get("term")
            if term and term not in categories:
                categories.append(term)
        authors = [
            name
            for author in entry.findall(f"{ATOM}author")
            if (name := _text(author, f"{ATOM}name"))
        ]
        papers.append(
            ArxivMetadata(
                external_id=external_id,
                title=_text(entry, f"{ATOM}title") or "",
                authors=authors,
                abstract=_text(entry, f"{ATOM}summary"),
                published=_text(entry, f"{ATOM}published"),
                url=url,
                pdf_url=pdf_url,
                categories=categories,
                doi=_text(entry, f"{ARXIV}doi"),
                venue=_text(entry, f"{ARXIV}journal_ref"),
            )
        )
    return papers


class ArxivClient:
    def __init__(
        self,
        base_url: str = "https://export.arxiv.org/api/query",
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        total_timeout_seconds: float | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        # Hard cap for one logical request, retries and backoff included.
        self.total_timeout_seconds = (
            total_timeout_seconds
            if total_timeout_seconds is not None
            else timeout_seconds * (max_retries + 1) + 4.0
        )
        self._client = client
        self._sleep = sleep

    def fetch_metadata(self, external_id: str) -> ArxivMetadata | None:
        params = {"id_list": normalize_external_id(external_id)}
        content = self._request(params)
        try:
            papers = parse_arxiv_feed(content)
        except ET.ParseError as exc:
            raise IngestionError(
                "The arXiv metadata response was malformed.",
                code="arxiv_invalid_response",
                retryable=True,
            ) from exc
        return papers[0] if papers else None

    def _request(self, params: dict[str, str]) -> bytes:
        client = self._client or httpx.Client()
        owns_client = self._client is None
        deadline = time.monotonic() + self.total_timeout_seconds
        last_timeout: BaseException | None = None
        last_error: BaseException | None = None
        try:
            for attempt in range(self.max_retries + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # Out of time: report the last real outcome (a rate limit
                    # or server error stays more informative than a timeout).
                    break
                retry_after: float | None = None
                try:
                    response = client.get(
                        self.base_url,
                        params=params,
                        timeout=min(self.timeout_seconds, remaining),
                    )
                    if response.status_code in (429, 503):
                        retry_after = _retry_after_seconds(
                            response.headers.get("Retry-After")
                        )
                        # The latest outcome wins: an earlier timeout must not
                        # mask a later rate limit or server error.
                        last_timeout = None
                        last_error = IngestionError(
                            "The arXiv API is rate limited or unavailable.",
                            code=(
                                "rate_limited"
                                if response.status_code == 429
                                else "arxiv_unavailable"
                            ),
                            retryable=True,
                        )
                    elif response.status_code >= 500:
                        last_timeout = None
                        last_error = IngestionError(
                            "The arXiv API is unavailable.",
                            code="arxiv_unavailable",
                            retryable=True,
                        )
                    elif response.status_code != 200:
                        raise IngestionError(
                            "The arXiv metadata request failed.",
                            code="arxiv_request_failed",
                            retryable=False,
                            details={"status": response.status_code},
                        )
                    else:
                        return response.content
                except httpx.TimeoutException as exc:
                    last_timeout = exc
                except httpx.HTTPError as exc:
                    last_error = exc
                if attempt < self.max_retries:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(0.5 * (2**attempt), 4.0)
                    )
                    self._sleep(min(delay, remaining))
        finally:
            if owns_client:
                client.close()
        if last_timeout is not None:
            raise IngestionError(
                "The arXiv metadata request timed out.",
                code="arxiv_timeout",
                retryable=True,
            ) from last_timeout
        if isinstance(last_error, IngestionError):
            raise last_error
        raise IngestionError(
            "The arXiv metadata request failed.",
            code="arxiv_unavailable",
            retryable=True,
            details={"cause": str(last_error) if last_error is not None else "unknown"},
        ) from last_error


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header expressed in seconds."""

    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        return None


__all__ = [
    "ArxivClient",
    "ArxivMetadata",
    "normalize_external_id",
    "parse_arxiv_feed",
]
