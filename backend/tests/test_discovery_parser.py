from __future__ import annotations

from datetime import date

import httpx
import pytest

from app.discovery import ArxivDiscoveryProvider, normalize_external_id

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <updated>2024-01-02T00:00:00Z</updated>
    <published>2024-01-01T00:00:00Z</published>
    <title>Example   Paper</title>
    <summary>  Abstract text.  </summary>
    <author><name>First Author</name></author>
    <author><name>Second Author</name></author>
    <link href="http://arxiv.org/abs/2401.00001v2" rel="alternate"
          type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.00001v2"
          rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.LG"/>
    <category term="cs.LG"/>
    <category term="cs.AI"/>
    <arxiv:doi>10.1234/example</arxiv:doi>
    <arxiv:journal_ref>Example Venue</arxiv:journal_ref>
  </entry>
</feed>
"""


def test_normalize_external_id():
    assert normalize_external_id("2401.00001") == "2401.00001"
    assert normalize_external_id("2401.00001v3") == "2401.00001"
    assert normalize_external_id("https://arxiv.org/abs/2401.00001v2") == "2401.00001"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2401.00001", "2401.00001"),
        ("2401.00001v3", "2401.00001"),
        ("https://arxiv.org/abs/2401.00001", "2401.00001"),
        ("https://arxiv.org/abs/2401.00001v2", "2401.00001"),
        ("https://arxiv.org/pdf/2401.00001", "2401.00001"),
        ("https://arxiv.org/pdf/2401.00001v7.pdf", "2401.00001"),
        ("http://export.arxiv.org/abs/2401.00001?context=cs", "2401.00001"),
        ("https://arxiv.org/pdf/2401.00001#section", "2401.00001"),
        ("https://arxiv.org/abs/cs/0601001v1", "cs/0601001"),
        ("https://arxiv.org/abs/2401.00001v2/", "2401.00001"),
        ("   ", ""),
    ],
)
def test_normalize_external_id_handles_urls_and_versions(raw, expected):
    assert normalize_external_id(raw) == expected


def test_discovery_parses_atom_feed():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, content=FEED)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = ArxivDiscoveryProvider("http://arxiv.test/api/query", client=client)

    papers = provider.search("transformers", limit=5, offset=10)
    assert seen[0]["search_query"] == "all:transformers"
    assert seen[0]["start"] == "10"
    assert seen[0]["max_results"] == "5"

    assert len(papers) == 1
    paper = papers[0]
    assert paper.external_id == "2401.00001"
    assert paper.title == "Example Paper"
    assert paper.authors == ["First Author", "Second Author"]
    assert paper.published == date(2024, 1, 1)
    assert paper.abstract == "Abstract text."
    assert paper.pdf_url == "http://arxiv.org/pdf/2401.00001v2"
    assert paper.url == "http://arxiv.org/abs/2401.00001v2"
    assert paper.categories == ["cs.LG", "cs.AI"]
    assert paper.doi == "10.1234/example"
    assert paper.venue == "Example Venue"


def test_get_paper_strips_version():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, content=FEED)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = ArxivDiscoveryProvider("http://arxiv.test/api/query", client=client)

    paper = provider.get_paper("2401.00001v4")
    assert paper is not None
    assert paper.external_id == "2401.00001"
    assert seen[0]["id_list"] == "2401.00001"
