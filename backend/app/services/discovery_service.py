from __future__ import annotations

from app.config import Settings
from app.errors import BadRequestError
from app.interfaces import DiscoveryPaper, DiscoveryProvider


class DiscoveryService:
    def __init__(self, provider: DiscoveryProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings

    def search(self, query: str, limit: int, offset: int) -> list[DiscoveryPaper]:
        cleaned = query.strip()
        if not cleaned:
            raise BadRequestError("Query must not be empty.", code="invalid_query")
        if limit < 1 or limit > 50:
            raise BadRequestError(
                "limit must be between 1 and 50.", code="invalid_limit"
            )
        if offset < 0:
            raise BadRequestError("offset must be non-negative.", code="invalid_offset")
        return self.provider.search(cleaned, limit, offset)
