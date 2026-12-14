from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_services, get_settings_dep
from app.schemas.common import ErrorResponse
from app.schemas.discovery import DiscoveryPaperOut, DiscoveryResponse
from app.services.discovery_service import DiscoveryService

router = APIRouter(tags=["discovery"])


@router.get(
    "/discovery/papers",
    response_model=DiscoveryResponse,
    responses={400: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
)
def discover_papers(
    q: str = Query(..., description="Search query"),
    limit: int = Query(10, ge=1, le=50),
    offset: int = Query(0, ge=0),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
) -> DiscoveryResponse:
    service = DiscoveryService(services.discovery, settings)
    papers = service.search(q, limit, offset)
    return DiscoveryResponse(
        items=[
            DiscoveryPaperOut(
                external_id=paper.external_id,
                title=paper.title,
                authors=paper.authors,
                published=paper.published,
                abstract=paper.abstract,
                url=paper.url,
                pdf_url=paper.pdf_url,
                source=paper.source,
            )
            for paper in papers
        ]
    )
