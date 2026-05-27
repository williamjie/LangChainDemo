from pathlib import Path

from examples.rag_agent.rag import load_documents, split_documents


def test_load_documents_reads_markdown_file(tmp_path: Path):
    source = tmp_path / "guide.md"
    source.write_text("# Title\n\nLangChain makes agent building easier.", encoding="utf-8")

    documents = load_documents(source)

    assert len(documents) == 1
    assert "LangChain" in documents[0].page_content


def test_split_documents_creates_chunks(tmp_path: Path):
    source = tmp_path / "guide.md"
    source.write_text("A" * 1200, encoding="utf-8")

    chunks = split_documents(load_documents(source), chunk_size=300, chunk_overlap=0)

    assert len(chunks) >= 3
