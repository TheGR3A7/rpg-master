import pytest

from app.documents import load_documents, parse_document


def test_lore_is_valid():
    docs = load_documents()
    assert any(d.secret for d in docs)
    assert all(d.text.startswith("## ") for d in docs)


def test_file_without_metadata(tmp_path):
    path = tmp_path / "bad.md"
    path.write_text("просто текст", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_document(path)
