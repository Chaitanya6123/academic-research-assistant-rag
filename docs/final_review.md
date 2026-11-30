# Day 14: Review of Interface, Documentation, and Results

## Verified during development

- Automated tests pass on Python 3.12 and 3.13, excluding 3 tests that need an embedding-model download.
- The interface was run in a browser with keyword retrieval and a local stand-in for the API. Verified and unverified citations, the evidence tab, and report download behaved as expected.
- The API test script handled success, rejected temperature, a wrong key, and a placeholder key against the local stand-in.
- Semantic and hybrid pipeline logic was tested with a fake embedder.

## Not yet verified

- [ ] Live LLM request with a real key
- [ ] Real embedding model with semantic and hybrid retrieval
- [ ] Real research PDFs
- [ ] Full answer-quality experiment and manual scoring
- [ ] Windows setup steps

## Interface walkthrough

- [ ] Both paper sources work
- [ ] All three retrieval methods work without a fallback warning
- [ ] Cited passages match the cited pages in the PDFs
- [ ] Unsupported questions produce an insufficient-evidence reply
- [ ] Downloaded report matches the screen

## Observations for Chet (his files were not changed)

1. `section_based_chunking` misses numbered headings such as `1 Introduction` and `2. Methods`; their text is merged into the preceding section.
2. The default embedding model truncates long input, so large section chunks are only partly embedded. This could bias the chunking comparison.
3. `hybrid_search` fuses only the top `top_k` results of each method; a larger candidate pool may help.
4. `extract_directory` matches only lowercase `.pdf` on case-sensitive systems.
5. `../tests/test_embedder.py` needs network access, including two input-validation tests.
6. In `pdf_extractor.py`, `import json` precedes the module docstring, so the docstring is not recognized.
