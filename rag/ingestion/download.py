"""PDF acquisition with validation, bounded retries and content hashing.

The PDF must be publicly reachable (arXiv needs no API key).  Downloading is
streamed so an unexpected huge response is rejected before it fills the disk, and
the file is written to a temporary path and atomically moved into place so a
failed download never leaves a half-written PDF behind.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from rag.ingestion.contracts import IngestionError
from rag.ingestion.types import DownloadedPdf

_PDF_MAGIC = b"%PDF-"
_RETRY_STATUS = {429, 500, 502, 503, 504}
_ALLOWED_SCHEMES = {"http", "https"}

Check = Callable[[], None]


def validate_pdf_url(url: str) -> str:
    """Only absolute HTTP(S) URLs are downloadable."""

    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise IngestionError(
            "The PDF URL must be an absolute HTTP(S) URL.",
            code="invalid_pdf_url",
            retryable=False,
            details={"url": url},
        )
    return url.strip()


class PdfDownloader:
    def __init__(
        self,
        *,
        timeout_seconds: float = 30.0,
        max_bytes: int = 100 * 1024 * 1024,
        max_retries: int = 2,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.max_retries = max_retries
        self._client = client
        self._sleep = sleep

    def download(
        self,
        url: str,
        destination: str | Path,
        *,
        check: Check | None = None,
    ) -> DownloadedPdf:
        url = validate_pdf_url(url)
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        last_error: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            if check is not None:
                check()
            try:
                return self._attempt(url, destination, check)
            except _RetryableDownloadError as exc:
                last_error = exc.__cause__ or exc
                if attempt < self.max_retries:
                    self._sleep(min(0.5 * (2**attempt), 4.0))
                    continue
                raise IngestionError(
                    "Downloading the PDF failed after retries.",
                    code="pdf_download_failed",
                    retryable=True,
                    details={"url": url, "cause": type(last_error).__name__},
                ) from last_error
        raise IngestionError(  # pragma: no cover - loop always returns or raises
            "Downloading the PDF failed.",
            code="pdf_download_failed",
            retryable=True,
        )

    def _attempt(
        self, url: str, destination: Path, check: Check | None
    ) -> DownloadedPdf:
        client = self._client or httpx.Client()
        owns_client = self._client is None
        temp_path: Path | None = None
        try:
            with client.stream(
                "GET",
                url,
                follow_redirects=True,
                timeout=self.timeout_seconds,
                headers={"Accept": "application/pdf"},
            ) as response:
                if response.status_code in _RETRY_STATUS:
                    raise _RetryableDownloadError(response.status_code)
                if response.status_code != 200:
                    raise IngestionError(
                        "The PDF could not be downloaded.",
                        code="pdf_download_failed",
                        retryable=False,
                        details={"url": url, "status": response.status_code},
                    )
                content_type = response.headers.get("content-type")
                temp_path = destination.with_name(
                    f".{destination.name}.{os.getpid()}.part"
                )
                digest = hashlib.sha256()
                total = 0
                first = True
                with temp_path.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        if check is not None:
                            check()
                        if first:
                            first = False
                            if not chunk.lstrip().startswith(_PDF_MAGIC):
                                raise IngestionError(
                                    "The downloaded file is not a PDF.",
                                    code="invalid_pdf",
                                    retryable=False,
                                    details={
                                        "url": url,
                                        "content_type": content_type,
                                    },
                                )
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise IngestionError(
                                "The PDF exceeds the configured size limit.",
                                code="pdf_too_large",
                                retryable=False,
                                details={"url": url, "max_bytes": self.max_bytes},
                            )
                        digest.update(chunk)
                        handle.write(chunk)
                if total == 0:
                    raise IngestionError(
                        "The downloaded PDF is empty.",
                        code="invalid_pdf",
                        retryable=False,
                        details={"url": url},
                    )
                os.replace(temp_path, destination)
                temp_path = None
                return DownloadedPdf(
                    path=str(destination),
                    content_hash=digest.hexdigest(),
                    size_bytes=total,
                    source_url=url,
                    retrieved_at=datetime.now(UTC).isoformat(),
                    content_type=content_type,
                )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _RetryableDownloadError(str(exc)) from exc
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)
            if owns_client:
                client.close()


class _RetryableDownloadError(Exception):
    pass


__all__ = ["PdfDownloader"]
