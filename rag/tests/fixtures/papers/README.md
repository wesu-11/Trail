# Real-paper test fixtures (manifest only — PDFs are not committed)

The regression tests in `rag/tests/test_real_papers.py` run against the real
PyramidTNT and Attention Is All You Need PDFs. **The PDF files are not
stored in this repository and must not be redistributed from it** — they are
gitignored (`*.pdf` in this directory) so the public repo stays clean. Only
this README and `SHA256SUMS` are committed.

## Provenance

| File | Paper | Source |
| --- | --- | --- |
| `2201.00978.pdf` | PyramidTNT: Improved Transformer-in-Transformer Baselines | arXiv:2201.00978 — https://arxiv.org/pdf/2201.00978 |
| `1706.03762.pdf` | Attention Is All You Need | arXiv:1706.03762 — https://arxiv.org/pdf/1706.03762 |

SHA-256 digests are pinned in `SHA256SUMS` (the single source of truth):
verify any local copy with `sha256sum -c SHA256SUMS` from this directory.

## How the tests obtain the PDFs

`test_real_papers.py` resolves each paper in this order, verifying the
SHA-256 digest against `SHA256SUMS` before any copy is processed:

1. `$TRAIL_TEST_PAPERS_DIR/<file>` if the env var is set;
2. a local copy in this directory (`rag/tests/fixtures/papers/<file>` —
   gitignored, for developers who already have the files);
3. a local copy in the repo-level `data/` directory (also gitignored);
4. **download** from the arXiv URL above into a fresh temporary directory
   created for the test process. This is the CI path: no PDFs are committed,
   uploaded as artifacts, or cached between runs.

Any download error or checksum mismatch fails the test loudly — the
real-paper tests never silently skip. To run them offline, place verified
copies in this directory or in `data/`, or point `TRAIL_TEST_PAPERS_DIR` at
a directory containing them.
