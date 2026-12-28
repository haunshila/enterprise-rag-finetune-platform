from rag.ingest import MAX_CHARS, chunk_markdown


def test_chunk_markdown_preserves_headings_and_ids() -> None:
    sample = (
        "# Prompt Injection\n"
        "Prompt injection occurs when untrusted user input alters model behavior "
        "or bypasses system instructions across enterprise workflows.\n\n"
        "## Mitigations\n"
        "Enforce strict privilege boundaries, validate retrieved context, and "
        "apply output filtering before invoking downstream tools."
    )

    chunks = chunk_markdown(sample, doc_id="owasp_llm01")

    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "owasp_llm01:c0"
    assert chunks[0]["section"] == "Prompt Injection"
    assert chunks[0]["text"].startswith("Document: owasp_llm01 | Section: Prompt Injection")
    assert chunks[1]["chunk_id"] == "owasp_llm01:c1"
    assert chunks[1]["section"] == "Mitigations"


def test_chunk_markdown_splits_long_section_with_overlap() -> None:
    paragraph = "RBAC metadata must be enforced as a mandatory pre-filter in Qdrant. " * 40
    sample = f"# Authorization\n{paragraph}"

    chunks = chunk_markdown(sample, doc_id="sec_rbac")

    assert len(chunks) >= 2
    assert all(len(c["text"]) <= MAX_CHARS + 120 for c in chunks)


def test_chunk_markdown_skips_tiny_fragments() -> None:
    sample = "# Title\nToo short.\n\n## Details\n" + ("Valid enterprise content. " * 6)

    chunks = chunk_markdown(sample, doc_id="doc_tiny")

    assert len(chunks) == 1
    assert chunks[0]["section"] == "Details"
