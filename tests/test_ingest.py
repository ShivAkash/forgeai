import logging

from pypdf import PdfWriter

from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.index import HybridIndex
from forgeai.ingest.loaders import LoadedDocument, load_document, load_folder
from forgeai.schemas import Chunk


def test_chunker_preserves_configured_word_overlap():
    document = LoadedDocument(
        filename="words.txt",
        kind="txt",
        content="one two three four five six seven eight",
        page_or_row_count=1,
    )
    chunks = chunk_document(document, chunk_size=4, overlap=2)
    assert len(chunks) == 3
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
    assert chunks[1].text.split()[-2:] == chunks[2].text.split()[:2]


def test_hybrid_retrieval_ranks_matching_policy_chunk_first():
    chunks = [
        Chunk(
            id="leave.txt#chunk-0",
            doc="leave.txt",
            text="Employees receive twenty days of annual leave each year.",
            ordinal=0,
        ),
        Chunk(
            id="travel.txt#chunk-0",
            doc="travel.txt",
            text="Travel expense receipts must be submitted within thirty days.",
            ordinal=0,
        ),
    ]
    hits = HybridIndex(chunks, alpha=0.5).search("annual leave days", top_k=2)
    assert hits[0][0].id == "leave.txt#chunk-0"
    assert hits[0][1] > hits[1][1]


def test_scanned_pdf_is_skipped_with_warning_when_text_docs_are_available(
    tmp_path, caplog
):
    docs = tmp_path / "docs"
    docs.mkdir()
    scanned_pdf = docs / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with scanned_pdf.open("wb") as handle:
        writer.write(handle)
    (docs / "policy.txt").write_text(
        "Employees receive 20 paid leave days each year.", encoding="utf-8"
    )

    with caplog.at_level(logging.WARNING):
        documents = load_folder(docs)

    assert [document.filename for document in documents] == ["policy.txt"]
    assert "Skipping PDF without a usable text layer" in caplog.text


def test_low_text_pdf_is_kept_with_warning(tmp_path, monkeypatch, caplog):
    class Page:
        def extract_text(self):
            return "Short note."

    class Reader:
        pages = [Page()]

    pdf_path = tmp_path / "low_text.pdf"
    pdf_path.write_bytes(b"fixture")
    monkeypatch.setattr(
        "forgeai.ingest.loaders.PdfReader", lambda _path: Reader()
    )

    with caplog.at_level(logging.WARNING):
        document = load_document(pdf_path)

    assert document.content.endswith("Short note.")
    assert "very little extractable text" in caplog.text


def test_large_csv_loads_all_rows(tmp_path):
    row_count = 6000
    csv_path = tmp_path / "large_catalogue.csv"
    rows = ["sku,description,price\n"]
    rows.extend(
        f"SP-{index:05d},marine replacement part {index},12.50\n"
        for index in range(row_count)
    )
    csv_path.write_text("".join(rows), encoding="utf-8")

    document = load_document(csv_path)

    assert document.page_or_row_count == row_count
    assert "SP-05999 | marine replacement part 5999 | 12.50" in document.content
