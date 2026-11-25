from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.index import HybridIndex
from forgeai.ingest.loaders import LoadedDocument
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
