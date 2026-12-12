from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from datetime import date

import httpx

from app.errors import AppError, UpstreamError, UpstreamTimeoutError
from app.interfaces import DiscoveryPaper

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"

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
    root = ET.fromstring(content)
    return [_parse_entry(entry) for entry in root.findall(f"{ATOM}entry")]


class ArxivDiscoveryProvider:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = client

    def _request(self, params: dict[str, str | int]) -> bytes:
        attempts = self.max_retries + 1
        last_timeout: Exception | None = None
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                if self._client is not None:
                    response = self._client.get(
                        self.base_url,
                        params=params,
                        timeout=self.timeout_seconds,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        response = client.get(self.base_url, params=params)
                if response.status_code == 429:
                    raise RateLimitError()
                response.raise_for_status()
                return response.content
            except httpx.TimeoutException as exc:
                last_timeout = exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    raise UpstreamError(
                        "arXiv request failed.",
                        details={"status": exc.response.status_code},
                    ) from exc
                last_error = exc
            except httpx.HTTPError as exc:
                last_error = exc
            if attempt < attempts - 1:
                time.sleep(min(0.25 * (2**attempt), 2.0))
        if last_timeout is not None:
            raise UpstreamTimeoutError(
                "arXiv request timed out.", details={"cause": str(last_timeout)}
            )
        raise UpstreamError(
            "arXiv request failed.",
            details={"cause": str(last_error) if last_error else ""},
        )

    def search(self, query: str, limit: int, offset: int) -> list[DiscoveryPaper]:
        params = {
            "search_query": f"all:{query}",
            "start": offset,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        return parse_feed(self._request(params))

    def get_paper(self, external_id: str) -> DiscoveryPaper | None:
        params = {"id_list": normalize_external_id(external_id)}
        papers = parse_feed(self._request(params))
        return papers[0] if papers else None
